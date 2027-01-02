# Training options

A guide to the options beyond the basics. Every one is on the Train page (new UI: under **All settings**; classic UI:
pick its section in the list on the left; each setting is explained beside it) and in the YAML config. The
[README](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/RulzTrainer/README.md#readme) has the full
detail.

Each section starts with what the option is for in a sentence or two. Click a line with a small arrow to open the detail:
how it works, its settings and what the tests showed.

The section and tab names here are mostly the classic UI's (the Train tab at `/classic`). The new UI, the default since
5.0.0, has the same settings under slightly different headings; its search box finds a setting by name.

## Settings a model cannot use (3.26.0)

When you pick a model, the options it can't use are greyed out with an orange note, so a run can't fail on a setting
the model doesn't support.

<details><summary>What picking a model changes</summary>

Picking a model greys out the options it cannot use, on the Train tab and in the Wizard, with an orange line under each:
*Not available for SDXL: ...*. Picking another model turns them back on.

Since 4.65.1, picking a model of another family also puts the LoRA's layers back to that model's defaults, because each
model names its layers and numbers its blocks its own way:

- The **Target layers** boxes tick its default groups.
- **Blocks to train** goes back to every block.
- A video model's **Layers photos train** and **Blocks photos train** are emptied.

A message names what was reset when you had changed it. Variants of one model (Krea-2-Raw and Krea-2-Turbo) keep your
ticks, and loading a config or a previous run brings its own.

On Krea 2 the **Target layers** also offer `text_in`, the text projection: the two layers that bring the text features
into the main blocks. It is off by default. Before, it trained only as part of `embed`, together with the image and
timestep layers and the final layer. diffusion-pipe trains it on Krea 2 and reports better results, without numbers. It
has not been measured here: race the default layers against the default with `text_in` first.

A config file that sets a refused value still stops at the start with the same reason, and so does a race row (race
rows are free text and are not greyed out).

</details>

<details><summary>Refused settings, by model</summary>

**Refused** settings would make the run fail or train something else. They are put back to their default (once, with a
message naming them), and a list loses the values the model refuses.

**SDXL** refuses:

- training maps, trigger attention, identity alignment and body alignment
- activation offload, keeping attention outputs (`checkpoint_save_attention`), block swap, model split, and kept blocks
  above 0
- the keel5_fb, keel3_fb and hull optimizers, and a Keel face gain with a Keel optimizer
- nvfp4 (for the model and for the sampling model)
- loss types other than mse, and sigma_sqrt weighting
- fine-tuning, network types other than lora, psoft and hra, DoRA, and the text embedder
- a sampling LoRA or training adapter
- your own noise levels for samples (`sample_sigmas`); Ostris MGIT and MiniMax-H3-Image refuse them too

**Anima** refuses a full fine-tune, the text embedder, a quantized text encoder, DoRA and network types other than lora,
psoft and hra.

**Every model that is not a video model** refuses clip frames above 1. The video models are MiniMax H3, PAN 2, the three
Wan 2.2 models, LTX-2.3 and LTX-2.5.

**The other lists** are in their own sections: [Ostris MGIT](#ostris-mgit-41220),
[Wan 2.2 A14B](#wan-22-a14b-4270) and [LTX-2.3 and LTX-2.5](#ltx-23-and-ltx-25-4260).

</details>

<details><summary>Ignored settings, by model</summary>

**Ignored** settings do nothing on that model: they are greyed out but keep their value.

| Setting | Does nothing on |
| --- | --- |
| The sampling **Shift** and skip-layer guidance | every model but MOSS-Image, the only one that reads them |
| SDXL's prediction and zero-terminal-SNR options | other models |
| Z-Image's Base / Turbo choice | other models |
| Ideogram 4's guidance LoRA (`guidance_lora`) | other models |
| Ostris MGIT's own settings (`mgit_*`) | other models |
| The clip mode and the photo layers (`still_lora_targets`, `still_lora_blocks`) | still-image models |
| Feed-forward chunk tokens (`ffn_chunk_rows`) | models other than MiniMax H3, P-H3-Image and MiniMax-H3-Image |
| Audio preservation | models other than MiniMax H3 |
| The resolution shift | SDXL, MiniMax-H3-Image and Ostris MGIT |
| Text-encoder quantization | SDXL and Ostris MGIT |
| The caption length (`max_token_length`) | Wan 2.2 and LTX (each uses its own fixed length) |
| The weight average and remote render | Wan 2.2 A14B |

</details>

### Settings that do not go together

The new UI greys out switches and choices that cannot work with what is set now, and says why under them.

<details><summary>How the check works</summary>

Since 4.129.0 the new UI's Train page asks the trainer's own start checks which switches and choices would be refused
with what is set now, and greys those out with the reason under them. For example: *Not with Optimizer prodigyplus. Pick
another optimizer first.*

- The name in the reason is a link to the setting that blocks it.
- Something that is already on is never greyed out, so it can always be turned off.
- The answer comes a moment after a change (about half a second to a second).
- Number boxes and race rows are not greyed out, and are still checked when you press Start.

</details>

<details><summary>Settings that are now refused before the model loads</summary>

Some settings used to pass every check at Start and fail only once the trainer had downloaded and loaded the model.
Since 4.129.0 the new UI's Start refuses them, and a run started any other way (the classic page, the queue, a rental)
stops in its first seconds, before any download or model load, with a reason that names the setting:

- a model file format the model has no file for (`model_file_quant`, `text_encoder_file_quant`), or PAN 2 with its files
  unset
- BOFT, GLoRA or HRA where a selected layer is too small (Krea 2's `text_fusion` projector at rank 16)
- `lora_blocks` or `lora_targets` that select no layer or cannot be read
- a race or `resolution_step_up` with reference photos and no probe prompt
- `high_noise_downscale` on Wan 2.2 I2V-A14B or Ostris MGIT
- a `split_plan` that does not cover the blocks
- `id_align_layer` or `attn_localize_layers` out of range (FIBO 2.0: only blocks 6, 14, 22, 30 and 38)
- LoRA Isolation with no trigger word
- a FastH3 file or folder as the MiniMax H3 model or its sampling model (newer than 4.129.0; see
  [Models and memory](RulzTrainer-Models-and-memory))
- edit pictures (`control_dir`) on a model that cannot train edits
- a negative learning rate or weight decay (or 0 for CAME)

These checks refuse only when the model is certain: a custom model file, a model link or a family the app can only guess
is let through as before. A FastH3 file or folder is the exception: its extra layer names it also when the model
type is `auto`.

</details>

## Adapter

The adapter is the kind of small add-on file the trainer makes. LoRA with the Wizard's rank is the safe choice; the
other kinds are for racing against it.

- **LoRA** is the usual one. The others are LoKr, LoHa, GLoRA, OFT, BOFT, DeLoRA, PSOFT, HRA and DoRA.
- **Combined kinds** train several at once: OFT + LoRA, OFT + LoKr, LoRA + LoKr, OFT + LoRA + LoKr.
- **A full fine-tune** trains the model itself and is turned into a LoRA afterwards.

<details><summary>LoRA: rank, alpha and the learning rate</summary>

- **LoRA** (rank and alpha; rank 16 by default on the Train tab, 32 when the Wizard sets up a character).
  - Alpha only scales the learning rate: each update is multiplied by alpha / rank. RulZ AI Trainer keeps alpha = rank
    (scale 1), so its rates are "at alpha = rank".
  - A rate from a tool that trains at another alpha converts as rate x alpha / rank: OneTrainer's presets, rank 16
    with alpha 1 at 3e-4, act like 1.9e-5 here, and the community keeps alpha at 1 or the square root of the rank so
    one rate works across ranks.
  - Since 3.42.0 a hint under Learning rate shows this equivalent whenever alpha differs from rank and warns when it
    is more than 3x off the model's recommendation.
  - It applies to LoRA, LoHa, GLoRA and DoRA, not to LoKr, OFT, BOFT, DeLoRA, PSOFT, HRA or a fine-tune (they train at
    scale 1), and gives no number for Automagic, Keel, Hull and Prodigy, which set their own rate.
  - OneTrainer's Klein presets also had a learning rate 10x too high for a while, so check Klein rates copied from
    them.
- **Scale LR to alpha = rank** (`lr_alpha_scale`, since 3.48.0, off by default) does the conversion for you: the rate
  you enter is taken as the rate at alpha = rank, and the run trains at rate x rank / alpha with weight decay divided
  by the same.
  - With Adam-type optimizers lora_up then moves as it would at alpha = rank; lora_down starts from the same random
    values, so it moves further relative to them than at alpha = rank: close, not identical.
  - It does nothing for Automagic, Keel, Hull, Prodigy, LoKr, OFT, BOFT, the combined kinds, DeLoRA, PSOFT, HRA or a
    fine-tune, nor when alpha equals rank.

</details>

<details><summary>LoKr, OFT and BOFT</summary>

- **LoKr** (`network_type: lokr`): a Kronecker adapter with one dial, `lokr_factor` (8 is Fizgig's measured default: its
  best likeness and more natural skin, about 20% slower steps). Files load in ComfyUI.
- **OFT** (`network_type: oft`): rotates each layer's output channels in blocks (`oft_block_size`, 32) instead of
  adding to the weights, which keeps the base model's structure. The OFT paper found it held a subject's identity
  better than LoRA and stayed stable in long runs (on Stable Diffusion; not yet measured here). `oft_constraint` > 0
  caps how far a layer rotates.
- **Scaled OFT learning rate** (`oft_scaled_lr`, v2.46.0, experimental): at one learning rate a bigger OFT block moves
  further per step (a block of 64 about twice as far as a block of 16), so a race of block sizes also races step
  sizes.
  - This gives each block size its own rate, `learning rate x sqrt(31 / (size - 1))`, so every size moves about as far
    as a block of 32 (block 32 unchanged).
  - After OneTrainer's Scaled OFT. Ignored by the self-tuning optimizers and Hull.
  - Never run in a real training here.
- **BOFT** (`network_type: boft`, since 4.62.0, not yet tested on real weights): butterfly OFT, OFT in several stages
  (`boft_stages`, 2). Each stage rotates the output channels in blocks after a shuffle, so the stages together mix
  channels that one OFT layer's blocks never touch, with far fewer weights than one big block.
  - It reuses `oft_block_size`, `oft_constraint` and `oft_scaled_lr`; each stage costs about one OFT's weights, step
    time and activation memory.
  - It is OFT's closest relative, and OFT is the one confirmed gain on Krea 2, which is why it is worth a race row;
    nobody has measured it here.
  - A layer with an odd number of outputs cannot take BOFT (leave it out of the LoRA targets).
  - No DoRA, kohya export, soups or post-hoc EMA, as for OFT.

</details>

<details><summary>Combined kinds: OFT + LoRA, OFT + LoKr, LoRA + LoKr, OFT + LoRA + LoKr</summary>

- **OFT + LoRA** (`network_type: oftlora`, since 4.65.0, not yet tested on real weights): OFT and a LoRA trained
  together on the same layers. The rotation turns the layer's own output, as OFT does, and the LoRA adds its change on
  top without being rotated, so the adapter keeps OFT's hold on the model's structure and can still add something new.
  - It uses OFT's `oft_block_size`, `oft_constraint` and `oft_scaled_lr`, and the LoRA's `lora_rank`, `lora_alpha` and
    `lora_plus_ratio`.
  - **Rotation lr ratio** (`oftlora_oft_lr_ratio`, 1) sets the rotation's rate as a multiple of the
    learning rate; Automagic and Keel set their own rates and ignore it.
  - One strength scales both halves in the trainer's samples and probes.
  - The saved file holds both halves under the key prefixes `rz_oft.` and `rz_lora.`, so it needs the **RulZ OFT +
    LoRA + LoKr Loader** node in ComfyUI (called RulZ OFT + LoRA Loader before ComfyUI-RulZnodes 1.18.0; see
    [ComfyUI](RulzTrainer-ComfyUI)).
  - No DoRA, kohya export, Hull, soups, post-hoc EMA or the intruder tool; weight noise touches only the LoRA half.
  - Whether it beats LoRA or OFT alone is not known yet: race them.
- **OFT + LoKr, LoRA + LoKr and OFT + LoRA + LoKr** (`network_type: oftlokr`, `loralokr`, `oftloralokr`, since 4.69.0,
  not yet tested on real weights): three more combined kinds, built like OFT + LoRA.
  - Each trains its parts together on the same layers and saves one file. An OFT part rotates the layer's own output;
    a LoRA part and a LoKr part add their change on top without being rotated.
  - The LoKr part is a plain LoKr (`lokr_factor`) and always runs at scale 1, so `lora_alpha` does not touch it; OFT +
    LoKr has no LoRA part, so `lora_rank` and `lora_alpha` do nothing for it.
  - Each kind uses its parts' own settings: `oft_block_size`, `oft_constraint`, `oft_scaled_lr` and the rotation ratio
    (`oftlora_oft_lr_ratio`) with an OFT part.
    - `lora_rank`, `lora_alpha` and `lora_plus_ratio` with a LoRA part.
    - `lokr_factor` with a LoKr part.
  - **LoKr lr ratio** (`combined_lokr_lr_ratio`, 1) sets the LoKr part's rate as a multiple of the learning rate.
    Automagic, Keel and Hull set their own rates and ignore both ratios (the log says so); prodigyplus refuses a ratio
    other than 1.
  - The Train tab shows each field only for the kinds that use it.
  - The saved file uses the key prefixes `rz2_oft.`, `rz2_lora.` and `rz2_lokr.`, a second family on purpose: the
    1.17.0 node, which only knows OFT + LoRA files, refuses such a file instead of loading part of it. It needs the
    **RulZ OFT + LoRA + LoKr Loader** node from ComfyUI-RulZnodes 1.18.0 or later (see
    [ComfyUI](RulzTrainer-ComfyUI)).
  - The same things are refused as for OFT + LoRA (DoRA, a full fine-tune, kohya export, Hull, soups, post-hoc EMA,
    the intruder tool, SDXL and Anima); weight noise touches the LoRA and LoKr parts, never the rotation.
  - Resume needs the same kind and the same rank, LoKr factor and block size for the parts the kind has.
  - Whether any of them beats LoRA, LoKr or OFT alone is not known yet: race them.

</details>

<details><summary>DoRA, LoHa and GLoRA</summary>

- **DoRA** (`dora: true`, on a LoRA, LoKr, LoHa or GLoRA): splits each layer's weight into a direction, which the
  adapter changes, and a magnitude per input channel that trains on its own.
- **LoHa and GLoRA** (`network_type: loha` / `glora`, since 4.52.0, experimental): two more LyCORIS adapters, added
  for completeness.
  - LoHa multiplies two rank-r pairs element by element, so its change can reach rank r squared with twice a LoRA's
    weights; GLoRA adds a change that scales with the layer's own weight plus a low-rank part.
  - Both use `lora_rank` and `lora_alpha` like a LoRA.
  - A GLoRA rank must stay below the smaller side of every layer it trains (the run names a layer that cannot take
    it), and a GLoRA file is exact for the base precision it was trained on.
  - LoHa files can be souped and used as sampling LoRAs; GLoRA files cannot.
  - Never run on real weights here; LoKr and DoRA tied a plain LoRA on Krea 2, so expect no gain.

</details>

<details><summary>DeLoRA, PSOFT and HRA (after PEFT)</summary>

- **DeLoRA** (`network_type: delora`, since 4.53.0, experimental, after PEFT): a LoRA whose direction and size train
  apart.
  - `lora_rank` sets the rank; `delora_lambda` (15, PEFT's default) caps the size of each layer's change, scaled by
    the layer's own weights; `lora_alpha` does nothing.
  - The change reaches lambda's size within the first steps and the learning rate then only turns its direction, so
    start at 10 to 100 times a LoRA's rate (PEFT used 1e-3) and lower lambda for a smaller change.
  - The file is a plain LoRA (it loads in ComfyUI and diffusers), so a DeLoRA run resumes only from its state folder.
  - Not with DoRA, LoRA+, Keel's face gain, races, SDXL or Anima.
  - PEFT's own FLUX.2 Klein test (one run each, 750 steps): DeLoRA 0.539 likeness against LoRA's 0.697, and more
    change to unrelated prompts (drift 0.461 against 0.262).
  - Never run on real weights here.
- **PSOFT** (`network_type: psoft`, since 4.58.0, experimental, after PEFT): an orthogonal method like OFT, kept
  inside each layer's top-r singular directions.
  - An SVD at the start of a fresh run finds those directions (`psoft_svd`: `lowrank`, fast, the default, or `full`,
    exact and much slower; `psoft_svd_niter`, 10, refines lowrank).
  - Training learns only an r x r rotation of them and, with `psoft_scales` (on), two scale vectors
    (`psoft_orthogonal`, on, keeps the rotation orthogonal).
  - `lora_rank` sets r; `lora_alpha` does nothing.
  - The SVD's time is logged: on a CPU 2.6 s for a 3072 x 3072 layer at rank 32, roughly 2 to 15 minutes for a 12B
    model; on a GPU it should be far faster (not measured).
  - The file is an exact plain LoRA of rank r (it loads in ComfyUI, diffusers and kohya-style tools, also on SDXL and
    Anima), so a PSOFT run resumes only from its state folder.
  - Not with DoRA, LoRA+, a fine-tune, Keel's face gain, Hull or races.
  - The rotation stays inside each layer's top directions, which may be too narrow to learn a new face.
  - Never run on real weights here.
- **HRA** (`network_type: hra`, since 4.60.0, experimental, after PEFT): trains `lora_rank` Householder reflections
  per layer (the rank must be even), a rotation-type change of each layer's input side like OFT's, starting exactly at
  the base model with about half a LoRA's weights.
  - It saves as a plain LoRA of its exact weight change (alpha = rank), so the file loads in ComfyUI and diffusers
    like any LoRA, and SDXL and Anima accept it; on a base of another precision than the one it trained on (trained on
    int8, used on bf16) the change is very slightly off.
  - `lora_alpha` does nothing; DoRA, LoRA dropout, an odd rank, Hull and a full fine-tune are refused, and weight
    noise is skipped.
  - Resume an HRA run from its state folder, not from the LoRA file.
  - Ported from Hugging Face PEFT (paper: Yuan et al. 2024); PEFT's Gram-Schmidt option is left out because it does
    not start at the base model.
  - Never run on real weights here: race it against OFT and a plain LoRA.

</details>

<details><summary>NoRA (`lora_init: nora_init` and `nora`)</summary>

- **NoRA** (Normalized Low-Rank Adaptation, arXiv 2608.31036, 5.34.0, LoRA only, DoRA works) normalises `lora_down` so
  that each input column has length 1 over the rank. In the setup it is under **LoRA start**.
  - `nora_init` (NoRA init): normalised once, right after the usual random start; from then on an ordinary LoRA.
  - `nora` (NoRA): normalised in every use while training. The saved file holds the normalised matrix, so it is a normal
    LoRA that loads anywhere.
  - **Use a much lower learning rate.** The normalised matrix is much larger than the usual random one, so the same
    learning rate changes the model far faster: roughly 34 times at rank 16 on a layer with 6,144 inputs. Where a LoRA
    trains at 1e-4, try 3e-6 to 1e-5, with alpha = rank. The run's log says so; no learning rate is changed for you.
  - Both are refused with other adapter kinds and with a fine-tune.
  - `nora` is also refused with the Keel optimizers and Hull, on the Wan 2.2 A14B expert pair, with `resume_from` and
    with `weight_noise_mode: absolute`. Ostris MGIT refuses both.
  - Continue a `nora` run from its training state (`resume_state`), only as a `nora` run.
  - In a race, set it per row, each with its own learning rate; in a relay race every row is `nora` or none is.
  - The evidence is from language models only. It has not been tested on real diffusion weights yet, so race it against
    the default start.

</details>

<details><summary>EVA start (`lora_init: eva`)</summary>

- **EVA start** (`lora_init: eva`, 4.54.0, LoRA only, DoRA works): instead of a random `lora_down`, a short pass over
  your training pictures (at most `eva_batches`, 32, forwards with no gradient; it stops sooner when every layer's
  directions have settled, `eva_tau` 0.99) finds the directions each layer's input varies in most, and `lora_down`
  starts as those.
  - `lora_up` stays zero, so step 0 is the base model, and the base weights are never touched (unlike PiSSA, which
    rewrites them and diverged on diffusion in the PRISM-LoRA paper).
  - `eva_rho` (2; 1 = off) lets a layer take up to rank x rho directions while the total stays the same, so the layers
    that explain the most get more rank and the file has a rank per layer (ComfyUI reads it exactly); `eva_rho` takes
    1 to 8.
  - `eva_whiten` divides each direction by the square root of its singular value.
  - `eva_batches` must be at least 2, and `eva_tau` is above 0 and at most 1.
  - EVA needs `network_type: lora` (LoKr, OFT and the others have no `lora_down`) and is refused on the Wan 2.2 A14B
    expert pair.
  - The pass has its own batches and noise, so training sees what a default run sees; the log gives its seconds and
    extra memory, and running out of memory stops the run.
  - Skipped on resume.
  - In a race the EVA rows share one pass and need `eva_rho: 1`.
  - The evidence for EVA is from language models (plus image classification); it has not been tested on real diffusion
    weights yet, so race it against the default start.

</details>

<details><summary>Step times, and where the files load</summary>

- Measured on Krea 2 (0.25 MP, 16 GB card): a step took 3.5 s with LoKr 8, 2.6 s with OFT block 32 (a third of the
  weights) and 4.9 s with LoKr 8 + DoRA.
- OFT, BOFT, DoRA, LoHa and GLoRA files load in ComfyUI exactly as trained (checked against ComfyUI's own adapter
  code); diffusers cannot read them. Race them against LoKr 8 to see which gives your subject the best likeness.

</details>

<details><summary>Video models: training on clips and photos</summary>

- **Frames per training clip** (`train_frames`, video models only: PAN 2, MiniMax H3, Wan 2.2 and LTX; the Train tab's
  Dataset section, next to the flip switch):
  - 1 trains on pictures and leaves video files out.
  - More trains every video file of the dataset (`.mp4`, `.mov`, `.webm`, `.mkv`, `.avi`, `.m4v`, each with a caption
    file of the same name) as a clip of that many frames at 24 frames per second; pictures in the same folder still
    train as stills.
  - PAN 2 rounds down to 4k + 1 frames (49 is 2 seconds), MiniMax H3 up to 17n + 5 (22, 39, 56, ...). Wan 2.2 and LTX
    have their own frame counts: see their sections below.
  - *Clip frames* (`train_video_mode`): *Real time from the start* (default) takes the first seconds of the video at
    their real speed; *Spread over the whole video* squeezes the whole video in, which speeds motion up, so trim
    videos to the part you want.
  - *Clip size* (`video_resolution`, default 512): a clip costs about one picture per latent frame (PAN 2: one per 4
    frames, MiniMax H3: 5 per 17), so keep clips small.
  - Face crops, region weights and the identity loss work on the pictures only; LoRA Isolation cannot be used with
    clips.
  - Measured on one RTX 5090: MiniMax H3 with 39-frame clips at 416 x 640 about 1.5 s per step and 27.6 GB at the
    peak, PAN 2 with 33-frame clips about 1.8 s per step and 28.1 GB.
  - MiniMax-H3-Image and P-H3-Image do not take clips.
- **Training data** and **Photos in a video dataset** (`still_lora_targets`, `still_lora_blocks`, video models only,
  since 3.32.0): the LoRA layers and blocks that a batch of **photos** trains, while clips train everything
  `lora_targets` / `lora_blocks` name.
  - Empty (the default) means photos train what clips train.
  - The *Feed-forward only* button sets the feed-forward layers, so photos teach the look and stay off the layers that
    make motion (the mixed recipe adamanthy uses in musubi-tuner).
  - Every batch holds only photos or only clips, because a bucket has one frame count.
  - On a photo batch the other layers still act in the forward pass and pass the gradient through, but take none
    themselves (their gradient stays empty, not zero), so momentum and weight decay leave them alone on that step; a
    clip's gradient from the same step is kept under gradient accumulation.
  - The **Training data** menu beside the model fills these settings in: *Video only* (clips, the whole LoRA on every
    block), *Photos only* (frames 1, feed-forward layers, `lora_blocks: all`) or *Photos + video (mixed)*; loading a
    config shows the preset it matches.
  - A run with no clips uses the photo settings as its LoRA layout and, on MiniMax H3, skips the automatic blocks
    20-49 (an empty block field there means blocks 20-49 for photo-only runs; the *All* button writes `all`).
  - Refused for configuration races and full fine-tunes; Hull's region gains and Keel's face tap skip the weights a
    photo batch does not train.
  - Unit and WebUI tested only, not yet run on a GPU.

</details>

<details><summary>Video models: clips as samples and probes</summary>

- **Frames per sample / Frames per probe** (`sample_frames`, `probe_frames`, video models only): 1 renders a still.
  - More renders a text-to-video clip at 24 frames per second, rounded down to 4k + 1 frames on PAN 2 (49 is 2
    seconds) and up to 17n + 5 on MiniMax H3.
  - On MiniMax H3 a 39-frame 416 x 640 clip sample takes 8-15 seconds with the turbo LoRA, and a 22-frame face probe
    about 8 seconds.
  - A clip is saved as an animated WebP beside its middle frame (`step000200_0.webp` next to `step000200_0.png`); the
    Samples tab plays the clip and everything else keeps reading the still.
  - A probe clip's middle frame is the one that gets scored, so the score says how the likeness holds in motion.
  - Clips cost much more time and memory than stills: about 0.35 megapixels and 17 to 49 frames is a sensible size
    (measured on one RTX 5090: a 49-frame 480 x 704 sample at 30 steps in about 30 seconds, 28.6 GB at the peak with
    the whole NVFP4 model on the card).
- **MiniMax H3 samples from pictures** (4.33.0, clip samples only, `sample_frames` above 1):
  - On the **FL2VA** base, **Sample start pictures** (`sample_start_images`) and **Sample end pictures**
    (`sample_end_images`) give each sample prompt a first and an optional last frame, as ComfyUI's image-to-video node
    does.
  - On the **Ref2VA** base, **Sample reference pictures** (`sample_reference_images`, one line per prompt, up to two
    pictures separated by `;`) give the subject to keep; write `<Picture 1>` in the prompt where it belongs.
  - Reference pictures also go through Qwen3-VL's vision tower, which is read from the text-encoder file you already
    have (about 1.2 GB of it, loaded once at the start and freed); pictures are read once when the run starts.
  - Reference pictures are read as training pictures are: upright, transparency on white, other colour profiles
    converted to sRGB and 16-bit grey scaled to 8 bits.
  - Training is unchanged: these only change the previews.
  - Pictures set on another base or on stills are ignored with a note in the log.
  - Rendered on real weights by a check script on an RTX 5090 (about 25 s and 28.5 GB for a 39-frame 512 x 768 clip;
    the first frame matches the start picture); not yet inside a training run and not compared with ComfyUI's renders.

</details>

<details><summary>Training adapters</summary>

A **training adapter** (`training_adapter`, the Train tab's LoRA section) is a LoRA that stays on while your LoRA trains
and off for samples and probes, and is never saved into your file.

| Model | Default adapter (`auto`, downloaded) |
| --- | --- |
| Qwen-Image 2.1 | Fizgig's |
| MiniMax H3 | ostris' v3 training adapter for the base you train (since 3.15.0): one file for FL2VA, one for Ref2VA, 0.31 GB each |
| P-H3-Image | ostris' P-H3-Image training adapter, what ai-toolkit trains it with |
| MiniMax-H3-Image | Fizgig's (since 4.93.0): `fizgig_minimax_h3_image_training_adapter.safetensors`, 0.15 GB |
| Ideogram 4.6 | Fizgig's (since 4.83.0); since 4.154.0 its version 2: `fizgig_ideogram_4.6_training_adapter_v2.safetensors`, rank 4, 21 MB |
| Z-Image Turbo | Fizgig's Z-Image adapter |
| Other models | None of their own. Any LoRA file can be used, at `training_adapter_strength` |

**Why they are needed, and what was measured:**

- **Qwen-Image 2.1.** Fizgig measured that LoRAs trained without one collapse into texture or wobble part-way, with
  nothing in the loss to show it (likeness 77 with it, 56 without).
- **MiniMax H3.** musubi-tuner saw one-frame H3 LoRAs trained without one break up within about 50 steps. The default
  before 3.15.0 was circlestone-labs' image adapter, still usable as a file. The v3 files have not trained a run here
  yet.
- **P-H3-Image** needs it because the model is step- and guidance-distilled.
- **MiniMax-H3-Image** is distilled the same way. In Fizgig's check, LoRAs trained without its adapter drew people as
  caricatures.
  - From 3.7.0 to 4.92.0 the default was ostris' (`minimax_h3_image_training_adapter_v1.safetensors`, what ai-toolkit
    trains it with), which still works as a file. The two have not been compared here, and Fizgig's has not yet been
    loaded on the real model.
  - circlestone-labs' adapter with nearly the same name (no version in the file name) is for MiniMax H3 itself, and is
    refused for it.
  - circlestone-labs' **undistill adapter** (`minimax_h3_image_undistill_lora.safetensors`, 0.62 GB, from
    circlestone-labs/MiniMax-H3-Image-Undistill-Lora) works as a file. The model has one output head for each of its 6
    noise levels, and this adapter was made so that they take any level. diffusion-pipe trains the model with it: use
    `timestep_sampling: logit_normal`, `timestep_shift: 1` and 1 MP or more. Not tested on a GPU here, and not compared
    with Fizgig's.
- **Ideogram 4.6.** With version 1 (`fizgig_ideogram_4.6_training_adapter.safetensors`, rank 16, 85 MB, still usable as a
  file) Fizgig measured close-up likeness 81.8 against 71.4 without an adapter at epoch 20, with skin keeping its
  texture. In his comparison of the two, version 2 kept more skin texture and followed the lighting better, and
  version 1 was a little ahead on likeness. Neither has been run here yet.

**Full fine-tunes** of these models keep the adapter on too, never in the fine-tune's saved changes or the LoRA extracted
from them. Other models' fine-tunes train without an adapter.

- **P-H3-Image and MiniMax-H3-Image:** since 4.92.0.
- **MiniMax H3:** since 4.89.0 (ostris' adapter), as Fizgig does.
- **Qwen-Image 2.1:** since 4.88.0. Not measured on a fine-tune; the November 2026 fine-tune results were made without it.
- **Z-Image Turbo:** since 4.86.0. Base fine-tunes train without one.
- **Ideogram 4.6:** as Fizgig trains them.

</details>

<details><summary>Full fine-tune, then extract a LoRA</summary>

- **Full fine-tune, then extract a LoRA** (`finetune`): trains the model's own weights one window of layers at a time
  and saves LoRAs extracted from the result (rank 64 by default).
  - It needs a much lower learning rate (1e-5) and long runs, and has no race, data parallel or weight average.
  - Fizgig found an extracted LoRA beats one trained at the same rank; not yet measured here.
  - Its weights are held near the original model's (`finetune_anchor`, 0.01: after each step they move back a little,
    the bounded drift of *Preserve and Personalize*, ICLR 2026) instead of decaying toward zero.
  - Other settings: `finetune_rotate_epochs` (1.0: the epochs each window trains before the next).
    - `finetune_extract_ranks` (`[64]`: the rank or ranks each save extracts).
    - `finetune_save_delta` (off: also saves the weight changes as `<job>_finetune.safetensors`, 2 bytes per weight).
    - `finetune_resume` (a delta file to continue from). Layers of the file that this run does not train (fewer
      targets or blocks) keep their changes: they stay in the model, do not train, and go into every later save. The
      saved files' settings name the targets and blocks of all of these layers. A LoRA run that continues from such a
      file with `lora_blocks` empty trains all of its blocks.
    - `finetune_step_in_backward` (off, Adafactor only, untested on a GPU: each layer steps inside the backward pass
      and frees its gradient, about 7 bytes per weight instead of 10, so larger windows; it takes no gradient clipping
      and needs `gradient_accumulation` 1).
  - It refuses `came`, races, data parallel, `resume_from` and `region_prior_weight`.
  - Each window change logs the GPU memory in use ("window 3 of 4 (...) from step 174, 6.8 GiB in use on the GPU"); it
    should be about the same at every change. Before v3.22.1 it could grow by a window's worth at each change and run
    out of memory a few windows in (see Recent versions on the [RulZ AI Trainer](RulzTrainer) page).
  - **How many windows:** you do not set a count.
    - The trainer fits the trained layers into as few windows as the *Window VRAM* budget allows
      (`finetune_window_gb`; 0 = auto: the free VRAM less the activation reserve, `finetune_reserve_gb`, 3 GB + 3 GB
      per megapixel), at a fixed estimate of bytes per weight for your optimizer.
    - Since v4.12.0, with *Window VRAM* at 0, it checks that estimate once, at the first window change: it measures
      what window 1 really took per weight and packs the other windows again into the memory free at that moment less
      8% of the card.
    - The new plan is used when it has fewer windows, or when a planned window would not fit; the log shows the
      measured figure and both counts.
    - A typed size is never changed.
    - It needs v4.12.1, which frees the last window at the change (before it, its weights were still on the card when
      the free memory was read).
    - Not yet run on a GPU.

</details>

## Ostris MGIT (4.122.0)

Experimental. [Ostris MGIT](https://huggingface.co/ostris/ostris_mgit_preview) is a preview by the maker of
ai-toolkit, and it is not a diffusion model. A picture is a grid of codes; training hides some of them and the model
guesses them. There is no noise, so some settings have nothing to act on.

- **Start.** Pick *Ostris-MGIT-Preview* in the Wizard. It sets ai-toolkit's defaults: rank 16, AdamW 8-bit at 1e-4,
  `reference` timesteps, previews at 30 steps and CFG 3.5. The download is one 17 GB file.
- **The weights will change.** A LoRA belongs to the version it was trained on. After an update, train again.
- **Its own settings:**
  - *First-step chance* (`mgit_first_step_chance`, 0.1) hides every code in that share of the steps.
  - *Picture-feature loss weight* (`mgit_feature_weight`, 1.0) compares the guessed picture with the real one; it costs
    about 1.5 GB of GPU memory and makes the steps that use it 70 to 80% longer, and 0 turns it off.
  - *Picture-feature cutoff* (`mgit_feature_cutoff`, 0.2) limits that to pictures with enough visible codes.
  - *Preview temperature* (`mgit_temperature` 1.0 to `mgit_temperature_end` 0.2) sets how freely previews pick codes.
- **Greyed out.** The form says why at each one:
  - Losses: the identity and body losses, Band loss and the other loss weightings, signal correction noise, the Keel
    face gain, LoRA Isolation's trigger-free pass.
  - Regions: the region prior, region watch and steering, region class weights, element boost.
  - Training: a full fine-tune, the EVA and NoRA starts, the `keel5_fb`, `keel3_fb` and `hull` optimizers, edit pairs,
    reward steps, parallel races, saving or stopping on the held-out score.
  - Previews: own sample noise levels, and the turbo and sampling LoRAs. There is no training adapter either.
- **Still on.** Region weights, caption dropout, flips, the weight average, weight noise, likeness probes, samples,
  resume, block swap and races one after another.
- **Training maps, region sweeps and held-out photos (since 4.123.0).** They work as for other models and only read;
  training does not change. A reading hides 25%, 50% or 75% of a picture's codes and counts how well the model guesses
  them, so the viewers say *Hidden* where they say *Noise* for other models. Compare the numbers between MGIT runs
  only.

| Precision (rank 16, 1 MP, batch 1, RTX 5090) | Peak GPU memory | Seconds a step |
| --- | --- | --- |
| bf16 | 19.2 GB | 0.70 |
| int8 | 12.2 GB | 0.55 |
| nvfp4 | 9.2 GB | 0.63 |
| int8, 18 blocks swapped | 8.6 GB | 0.57 |
| nvfp4, 14 blocks swapped | 7.5 GB | 0.61 |

In short tests on one person, face likeness rose quickly for a few hundred steps and then slowly: 18% untrained, about
40% after 200 to 600 steps, 45% at step 2000. Four times the learning rate scored the same. Not tried yet: cards under
32 GB, two GPUs, styles, self-training and LoRA types other than plain LoRA.

## MiniMax H3: voices and sound (4.121.0)

Experimental, and not yet run on the real model. H3 makes sound with its video, so a LoRA can learn a voice. Train
only your own voice or a voice you have permission to use.

- **Video clips with sound.** With *Frames per training clip* above 1 and *Clip frames* on *Real time from the start*,
  a clip trains its own sound beside its picture. Silent clips, *Spread* clips and pictures train no sound.
- **Recordings.** Put `.wav`, `.mp3`, `.flac`, `.m4a`, `.aac`, `.ogg` or `.opus` files in the dataset, alone or beside
  pictures and clips. *Frames per training clip* can stay at 1. Use one spoken line per file, with a `.txt` of the
  same name holding the exact words.

<details><summary>Length, loss weight, audio preservation, hearing it and resuming</summary>

- **Length.** A recording trains up to 15.083 seconds. A longer one trains its start only, with a warning; one under
  0.3 seconds is skipped. The end is padded with silence to the next length H3 takes. A completely silent file stops
  the run and is named.
- **Same name.** A recording with the name of a video clip in the same folder is left out, because the clip brings its
  own sound.
- **Audio loss weight** (`audio_loss_weight`, default 1.0) sets how much the sound counts. At 0 clips train as before
  4.121.0 and recordings are left out.
- **Audio preservation** (`audio_preservation_weight`, 4.158.0, experimental, default 0 = off; 0.1 is a start).
  - H3 has no audio-only layers, so a LoRA trained on pictures or silent clips also changes the layers that make
    sound.
  - With a weight above 0, each batch without sound gets a second pass: the model is given made-up sound on a short
    silent clip with the batch's captions, and its sound is held to what it makes with the LoRA off.
  - `audio_preservation_every` runs it every N steps (default 1).
  - The step line shows it as `audio keep`.
  - It costs two small extra forwards and a backward.
  - Not with a full fine-tune or a parallel race.
  - From AkaneTendo25's musubi-tuner; not tested on the real weights.
- **Layers.** Pictures with recordings train blocks 20 to 49, as pictures alone do. Video clips train every block.
- **Hearing it.** Set *Frames per sample* to 56 or more: each clip sample is saved as an `.mp4` with sound beside the
  animated WebP. At 1 the samples are silent pictures.
- **Resuming.** A training state saved before 4.121.0 resumes without sound. To add sound, start a new run, or set
  `resume_from` to the LoRA.

</details>

## Module dropout (4.120.0)

**Module dropout** (`module_dropout`, 0 to 0.9, default 0 = off) skips whole LoRA layers at random. On each training
batch every layer is left out with that probability, and the output of the layers kept is multiplied by 1 / (1 - p),
so on average the LoRA keeps its strength. The method is Drop-LoRA-Path (Samar Khanna, November 2026).

Its author measured it on language models only, and it has not been tried on a real training run in RulZ AI Trainer
yet, so race it before relying on it.

<details><summary>Range, limits and races</summary>

- It may help a small set that is seen many times, where a LoRA can overfit. 0.1 to 0.3 is the range to try.
- At least one layer always stays on. Likeness probes, samples and saved LoRAs always use the whole LoRA.
- It is not `lora_dropout`, which drops values at the input of each layer.
- A run that uses it trains without `torch.compile`, also when only one row of a race uses it, so it can be slower.
- A full fine-tune has no LoRA layers, so the setting does nothing there.
- In a configuration race it can be set per row, for example `module_dropout=0`, `module_dropout=0.1` and
  `module_dropout=0.3`. Rows with the same seed skip the same layers at the same step, as far as their rates allow.

</details>

## Merge LoRAs into the model (4.68.0)

Train a new LoRA on top of a model that already has other LoRAs in it (a style LoRA, a body LoRA, a distillation LoRA
of your own) without first making a merged checkpoint. Not yet run on real weights.

<details><summary>How it works and how to use it</summary>

- **What it does.** Each LoRA in the list (`merge_loras`) is added to the model's own weights as the model loads,
  before it is quantized (int8, int8 ConvRot, NVFP4), in list order, each at its own strength, with the same math as
  ComfyUI's LoRA loader (LoRA, LoKr, LoHa, DoRA, full `diff` patches, bias and norm offsets).
  - Nothing is written to disk.
  - It is on for training, samples and likeness probes, on this PC and on vast.ai alike, for every model family, video
    models included.
- **How to use it.** Train tab, Model section, **Merge LoRAs into the model** (new UI: Adapter, **Merge LoRAs before
  training**): press **Add a LoRA**, pick the file, set the strength (-10 to 10, default 1.0), and use the arrows to
  reorder or the cross to remove a row.
  - For Wan 2.2 A14B each row also picks the high-noise expert, the low-noise one or both.
  - In a config file: `merge_loras: [{path: style.safetensors, strength: 0.8}, {path: body.safetensors}]` (`expert` is
    `both`, `high` or `low`; the last two only for Wan 2.2 A14B).
- **What is saved.** Only the new training. The LoRA file does not hold the merged LoRAs; its metadata
  (`rulztrainer_merged_loras`) and its model card name them (file name, size, hash, strength). Use the new LoRA in
  ComfyUI with the same LoRAs loaded first, in the same order, at the same strengths.

</details>

<details><summary>What is refused, warnings and limits</summary>

- **What is refused.** A LoRA that matches no layer of the model (a partial fit only warns; the same holds for a
  separate sampling model).
  - OFT, BOFT, GLoRA and combined adapter files (OFT + LoRA, OFT + LoKr, LoRA + LoKr, OFT + LoRA + LoKr).
  - Tucker-decomposed LoKr, LoHa or LoCon files (the merge reads only a plain added weight).
  - A missing file, or one that is not a LoRA, stops Start, Add to queue and Send before anything loads.
  - The text-encoder parts of a LoRA are not merged (a warning says how many were skipped).
- **Resume.** Resuming a training state or a fine-tune with a different merge (other files, strengths, experts or
  order) is refused. Files are compared by content, so a file that Send renamed on the instance still matches.
- **vast.ai.** Send uploads the merge files with the run's other model files and points the sent config at them.
  Remote render (samples drawn on a helper instance) is off while LoRAs are merged, because the helper has no copy of
  them.
- **Warnings on the Monitor** (4.123.2; before, only the log had them).
  - The Monitor shows a warning when a LoRA fits the model only in part, holds text encoder parts that are not merged,
    has strength 0, is listed twice, or names another model family in its metadata. Training goes on.
  - A LoRA whose metadata names a model family the trainer knows, other than the run's, is refused.
  - Family names match whatever their dashes, dots and underscores (4.128.1): ai-toolkit's `minimaxh3image` is the
    trainer's `minimax-h3-image`.
  - A separate sampling model is covered too, but not one that a second GPU loads for itself: the log has those.
- **Limits.** SDXL LoRAs that use the original SDXL layer names (`input_blocks`, `middle_block`, `output_blocks`; most
  SDXL LoRAs made with kohya's sd-scripts) match no layer of the trainer's SDXL model and are refused. A file whose
  metadata does not name its model family is only checked against the model when the model loads, which on vast.ai is
  after the upload.

</details>

## Likeness-filtered self-training

Halfway through, the trainer makes its own pictures with the LoRA, keeps the ones that look most like your subject and
trains on them too. Off by default.

<details><summary>Self-training settings</summary>

`selftrain` renders `selftrain_images` (32) pictures with the LoRA at `selftrain_at` (0.5) of the steps.

- It keeps the clean ones that score above `selftrain_min_likeness` (60) and the probes' smoothed score, up to
  `selftrain_share` (0.2) of the photos.
- It trains on them at `selftrain_weight` (0.5) in place of the last round's.
- Prompts: `selftrain_prompts` (empty: varied ones from the trigger word).
- Needs face or body references; not with `race_parallel`. See [Character LoRAs](RulzTrainer-Character-LoRAs).

</details>

<details><summary>Copy check (`copy_check`)</summary>

`copy_check` (`auto`: on with self-training; `on`: also logged on every probe; `off`) compares pictures with the
training photos using the SSCD copy detector.

- Self-training leaves out a picture above `copy_max` (0.5, or the photos' own typical match among themselves + 0.1
  when higher) as "copies a photo".
- Each probe logs its closest photo and `likeness.jsonl` keeps `copy`, `copy_of` and `copy_baseline`.
- Unless it is `off`, it also names any two training photos that are nearly the same picture before training starts
  (v2.42.0; see [Character LoRAs](RulzTrainer-Character-LoRAs)).

</details>

<details><summary>Probes, samples, maps and sweeps on the second GPU</summary>

`probe_async` (off by default; WebUI: *Render probes on the second GPU*) renders the likeness probes on the idle
second GPU (`probe_device`, default the first of `devices` that is not the training GPU) in a separate process with
its own copy of the model, while training goes on.

- Each probe's decisions land when it is scored, up to `probe_every` steps later, and a best checkpoint still saves
  exactly the weights that were scored.
- The final probe renders on the training GPU.
- Measured on Qwen 2.1 (training on a 5060 Ti, probes on a 4060 Ti): 10% faster with small probes every 20 steps, 24%
  faster with 3 seeds at 1024 px every 80 steps; slower when a probe takes longer on the second GPU than `probe_every`
  steps take.
- Needs `multi_gpu: off`; not used in a race or a fine-tune.

Since 3.43.0 three more switches use the same second GPU, each on its own (WebUI: next to *Render probes on the second GPU*):

| Switch | Moves to the second GPU | What acts late |
| --- | --- | --- |
| `probe_async` | likeness probes | the controller, best checkpoint and stop |
| `sample_async` | sample rounds (`sample_prompts`) | nothing; the pictures land under their step's name |
| `maps_async` | training maps | nothing; each capture is written when it is in |
| `sweep_async` | region sweeps | held-out best (saves the exact swept weights), `holdout_patience` stop, sweep steering |

Samples before training and the final samples stay on the training GPU.

- Probes and samples use the sampling model; maps and sweeps need the model the run trains (same quantization, LoRA
  slots and training adapter, no sampling LoRAs).
- Without `sample_model_path` one model serves both; with it a second model is loaded, and if that does not fit, maps
  and sweeps run on the training GPU.
- If the second GPU's process fails, everything returns to the training GPU and outstanding samples, maps and sweeps
  are redone from the weights they were queued with.
- Run on real GPUs since 3.43.1.
- Since 3.45.0 the Monitor's **Second GPU** tile shows the job the second GPU is on, the step whose weights it reads,
  what is queued next and how many of each kind it has done.

</details>

<details><summary>Splitting a sweep over both GPUs (`sweep_split`)</summary>

**Splitting a sweep (`sweep_split`, since 3.50.0, never run on real GPUs yet).** With `sweep_async` on, a sweep on a
big dataset can take longer than the sweep interval, and training then waits for it. With *Split the region sweeps
with the training GPU* on, each sweep's pictures are divided.

- The second GPU reads the held-out pictures (always, so a held-out picture never changes GPU between sweeps) and as
  many training pictures as it can finish before the next sweep is due: 0.8 of the interval at the recent seconds per
  step, less its time on probes, samples and maps, at its own measured seconds per picture.
- The training GPU reads the rest at once, between steps, with the same weight average.
- The readings merge into one sweep row, with the same numbers as an unsplit sweep apart from GPU rounding.
- If the second GPU keeps up, nothing is read on the training GPU; if training still waited for a sweep, the second
  GPU's share shrinks for later ones.
- The first and last sweeps are split by speed.
- The log line reads *Region sweep at step 400 (30 on cuda:1 in 41.0s, 12 here in 18.5s)*.
- If the second GPU fails, its part is read again on the training GPU.

**Probes go first (since 3.50.0).** The second GPU reads a sweep one picture at a time and runs a probe or sample
round that arrives in between, so a long sweep no longer holds probes back. The Second GPU tile may still name the
sweep while such a probe renders.

</details>

## Seed soup

Averages two or more finished LoRAs into one, picking the mix the likeness probes score best, instead of training.

<details><summary>Settings</summary>

`soup_files` (2+ LoRA / LoKr / LoHa files, with `steps: 0`) averages their weight changes into one LoRA instead of
training, picked greedily by the likeness probes at `soup_strengths` (1.0, 1.15, 1.3), saved at `soup_rank` (32; 0 =
exact) as `<job>_soup.safetensors`. `scripts/soup.py` makes the plain average without the model. In the new UI, seed
soup is also on the Compare page (**Average**). See [Character LoRAs](RulzTrainer-Character-LoRAs).

A LoCon file (one that also trains convolutions larger than 1 x 1) is refused, here and in post-hoc EMA. A file that fits
no layer of the run's model stops the run before anything renders.

</details>

## Second stage: likeness reward fine-tuning

An optional extra stage after training: the LoRA makes groups of pictures, the likeness scorer rates them, and the
better ones are made more likely.

<details><summary>The reward stage</summary>

`reward_steps` > 0 runs an online reinforcement-learning stage after the steps: groups of the LoRA's own pictures are
rated by the likeness scorers and the better ones made more likely (Flow-GRPO).

- Settings: images per step (4), KL penalty (0.04), learning rate (2e-5), trained denoising steps (4), sampler noise
  (0.7), size and prompts.
- The probes keep running every `probe_every` reward steps and once more as the stage ends, so the final LoRA's
  likeness is always scored.
- Each picture's face and body scores are capped far below a stranger's, so a body that differs from the body
  references only in clothing or framing (clothed prompts, unclothed references) can't outweigh the face; reward
  prompts like the body references, or body weight 0, let the body count.
- See [Character LoRAs](RulzTrainer-Character-LoRAs).

</details>

<details><summary>Probe every (reward steps) (`reward_probe_every`)</summary>

**Probe every (reward steps)** (`reward_probe_every`, since 4.6.0) gives the stage its own probe cadence: 0 keeps it
on `probe_every`; N probes after every N reward steps (1 = after each step), even with `probe_every` 0 (it needs face
or body references).

- These probes only watch: they never end the stage, while the best checkpoint is still kept.
- The stage takes a baseline probe as it starts (the last probe is reused when it scored the same weights).
- After each probe the log and the Monitor's likeness chips show **Likeness since reward stage began** (points, with
  face and body) and **Pictures changed** (the mean pixel difference between each probe picture and the baseline
  picture of the same prompt and seed, in % of 0-255).
- `status.json` keeps them as `reward_change`.
- To reward-tune a finished LoRA and watch every step: Steps 0, the LoRA in **Resume from**, **Reward steps** above 0
  and **Probe every (reward steps)** 1.

</details>

## Training-only losses inside the model

Three experimental extra lessons for character LoRAs that push the trigger word, the face and the build to stick to
the person in the picture.

<details><summary>The three losses</summary>

- **Trigger attention on the subject** (`attn_localize`, weight 0.05): in a few attention layers, the share of each
  picture region's attention to the caption that goes to the trigger word; the loss is the part of it off the person.
  Needs a trigger word; on FIBO 2.0 it is read in the injection blocks' cross-attention.
- **Identity alignment** (`id_align`, weight 0.05): the face tokens after one block, averaged and mapped by a small
  throwaway network onto the photo's ArcFace embedding (REPA-style representation alignment, aimed at identity).
- **Body alignment** (`body_align`, off, weight `body_align_weight` 0.05): the same idea for the build: the person's
  tokens are mapped onto the photo's DINOv2 body-window embedding.
- All three reuse the region maps and face analysis, change nothing in the saved file and cost about nothing in step
  time on Krea 2.
  - They are race keys; the parallel race and a fine-tune run without them.
  - Settings: `attn_localize_layers` (the blocks it reads, such as `14,21`; empty = automatic, on FIBO 2.0 its
    injection blocks), `id_align_layer` (-1 = a third of the depth).
  - All three weights must be 0 or more.
  - They are refused on SDXL, LTX-2.3, LTX-2.5, Wan 2.2 A14B and Ostris MGIT.

</details>

## Core training settings by name

The everyday settings with their config names and defaults, for anyone who edits a YAML config or reads a log.

<details><summary>Table of the core settings</summary>

| Setting | Default | What it does |
| --- | --- | --- |
| `job_name`, `output_dir` | `my_lora`, `output` | The run's name and the folder its files go under. |
| `seed` | 42 | The training seed. |
| `steps` | 2000 | Optimizer steps (0 runs no training: seed soup, probe noise check or the reward stage alone). |
| `batch_size`, `gradient_accumulation` | 1, 1 | Pictures per step and steps added up before the optimizer moves. Both must be 1 or more. |
| `learning_rate` | 1e-4 | The rate the optimizer starts from (see [Learning rate and optimizers](#learning-rate-and-optimizers)). |
| `weight_decay` | 0.01 | AdamW-style decay (a fine-tune uses `finetune_anchor` instead). |
| `max_grad_norm` | 1.0 | Gradient clip (Hull has its own clip, `hull_clip`). |
| `warmup_steps` | 50 | Steps of warm-up (`warmup_fraction` replaces it when above 0). |
| `lora_rank`, `lora_alpha` | 16, 16 | LoRA size and scale (see [Adapter](#adapter)). |
| `lora_dropout` | 0.0 | Dropout inside the LoRA. It acts on LoRA, OFT + LoRA, LoRA + LoKr, OFT + LoRA + LoKr, DeLoRA and PSOFT. With LoKr, LoHa, GLoRA, OFT, BOFT and OFT + LoKr it does nothing, and the run says so. HRA refuses a value above 0. |
| `module_dropout` | 0.0 | Skips whole LoRA layers at random on each batch, 0 to 0.9 (see [Module dropout](#module-dropout-41200)). |
| `lora_targets`, `lora_blocks` | empty | Which layer groups and which blocks train (for example `0-41`, `21-41`, `10-31,40`, `even`, `odd`, `all` or `none`). Empty means the model's own default groups and all blocks. |
| `train_text_embedder` | off | Also trains the small text projection inside the model. Refused on SDXL, Anima, LTX-2.3, LTX-2.5, Wan 2.2 A14B and Ostris MGIT. |
| `lora_plus_ratio` | 0 | LoRA+: the learning rate of `lora_up` is the rate times this (0 or 1 = off, 16 = the LoRA+ paper). AdamW-style optimizers only; DeLoRA and PSOFT refuse a value above 1. |
| `resolution` | 1024 | Training size: the picture's area is `resolution` squared, whatever its shape; buckets are multiples of 16. `resolutions` (megapixels; the form offers 0.25 to 4, a config file takes anything above 0 up to 16) trains at several sizes. |
| `min_bucket_side`, `max_bucket_side` | 512, 2048 | Limits for extreme shapes (see [Several datasets and resolutions](#several-datasets-and-resolutions)). |
| `resolution_step_up` | off | Trains the lowest resolution first and moves up when the likeness probes stop improving: `step_up_patience` (1) probes without improvement before moving up, `step_up_stop_patience` (1) at the top before stopping. Needs likeness probes; not with region sweeps, unless `step_up_holdout` is on. |
| `step_up_holdout` | off | Since 4.141.0 (*Step up on the held-out photos*): the step-up and the stop at the top follow the held-out photos' score instead of the likeness probes. See the list under this table. |
| `flip_augment` | off | Flips pictures left to right. Hull's body regions refuse it. |
| `caption_ext` | `.txt` | The caption file's extension, with or without its dot. |
| `trigger_word` | empty | The trigger word. A dataset entry can set its own. |
| `caption_dropout` | 0.05 | Share of steps that drop the caption (0 to 1). `caption_dropout_keep_trigger` (on) keeps the trigger word in a dropped caption: the dataset's own, else the run's, and with LoRA Isolation the joined word. |
| `cep_gamma` | 0 | Caption embedding noise (Conditional Embedding Perturbation), since 5.20.0: random noise on the encoded captions while training, in percent of each token's size (0 = off, up to 15). OneTrainer suggests 2; not yet measured here. |
| `caption_lines` | off | Every non-empty line of a `.txt` caption is its own caption; each time the picture trains, one line is picked at random. |
| `folder_repeats` | off | A sub-folder named `<N>_<name>` (for example `10_portraits`) makes its pictures train N times per epoch, times the dataset's own repeats. |
| `skip_unreadable_images` | off | What to do with pictures that are cut off (an interrupted copy or upload). Off: the run stops before it loads the model and names all of them. On (*Skip unreadable pictures*): it trains without them, control pairs, regularisation pictures and likeness references included, and lists them in the log. |
| `max_token_length` | 1024 | Caption length in tokens (SDXL is held at 77; the Wan 2.2 and LTX models fix their own). |
| `cache_dir` | `<dataset>/.rulz_cache` | Where the latents, text embeddings and the face and body analysis are cached. A run stopped on the way goes on from what is there (the analysis is saved about once a minute). `recache` rebuilds them. |

**`step_up_holdout` in detail.** The held-out photos' score comes from the region sweeps. It says what the model learns of
the person on photos it never trained on.

- The two counts of `resolution_step_up` then count sweeps (one an epoch unless `region_sweep_every` says otherwise), and
  a rise counts when it is more than half a point.
- The sweeps read every picture at the highest resolution for the whole run, so one score runs through every stage; a
  sweep costs what it would in a run at that resolution.
- It needs `holdout_images` or `holdout_percent`, and still the likeness probes, which take over if the sweeps cannot
  start or fail.
- `holdout_patience` is replaced by the count at the top.
- Not with `keel_lookahead_step_up`, not in a race, and not for LTX-2.3, LTX-2.5, Wan 2.2 A14B or Ostris MGIT.
- No run on a real GPU has tried it yet.

</details>

## Noise levels (timestep sampling)

Which noise levels the model practises on during training. The default (logit_normal) suits most runs; each model
family also has its own reference recipe.

<details><summary>The choices and the numbers behind them</summary>

The setting is `timestep_sampling` (default `logit_normal`). `shift` is an old name for `uniform` plus `timestep_shift`.

| Choice | What it does | Its numbers (default) |
| --- | --- | --- |
| **logit_normal** (the default) | a bell-shaped draw | `logit_mean` (0) and `logit_std` (1) shape it |
| **sigmoid** | a logit-normal draw too; use it for one on SDXL | `sigmoid_scale` (1) |
| **uniform** | every level alike | |
| **identity**, **content** | more low-noise steps, where faces and detail form | `content_power` (3): sigma = u^p for `content` |
| **style** | more very noisy steps, where an art style is learned | `content_power` (3): 1 - u^p |
| **logsnr** | more very noisy steps too: the style-friendly sampler from a paper, for style LoRAs | `logsnr_mean` (-6) and `logsnr_std` (2, must be above 0) |
| **reference** | the model families' own recipe | |

- `timestep_shift` (1) shifts every sampled level; `sigma_min` (0) and `sigma_max` (1) limit the range that is trained.
- On SDXL the default `logit_normal` is replaced by `reference` (its own uniform timesteps) with a log line; use `sigmoid`
  for a logit-normal draw there. LTX-2.3 and LTX-2.5 replace the default by `reference` too.
- **On MiniMax-H3-Image**, *reference* trains only at the 6 noise levels the model samples at (1, 0.968, 0.888, 0.75,
  0.533, 0.232), picked evenly, each through the output head made for it, as ai-toolkit trains the model (since 3.7.0).
  - Timestep shift, the sigma range, clean share and timestep buckets do not move them.
  - The other choices train that model at noise levels in between, which its sampling never uses; the log warns about it.

</details>

<details><summary>Resolution shift (`resolution_shift`)</summary>

- **Resolution shift** (`resolution_shift`, since 3.40.0, off by default): shifts the noise levels of every choice
  except *reference* toward the noisy end by an amount that grows with the image size, as the models' samplers do
  (exp(mu), mu from 0.5 at 256 latent tokens to 1.15 at 4096: about x1.9 at 512 px, x3.2 at 1024 px).
  - Krea 2, Qwen-Image 2.1, FIBO, FLUX.2 Klein and Ideogram 4 use their own sampler's numbers. It multiplies with
    Timestep shift; timestep buckets, the curriculum, the sigma range and clean share keep working.
  - *Reference* already carries the model's own shift, so the switch does nothing there, nor on SDXL, MiniMax-H3-Image
    and Ostris MGIT.
  - The OneTrainer community reports 1024 px learning far better with it; it has not been raced here yet, so compare
    it with *reference* at a fixed learning rate before relying on it.

</details>

<details><summary>Clean-end share (`clean_share`)</summary>

**Clean-end share** (`clean_share`) sets what share of steps land in the clean half, and can change by epoch. The buttons
fill in Fizgig's values:

| Button | Value | What it means |
| --- | --- | --- |
| *Slide* | `60:7:30:8:3` | for MOSS-Image: 60% until epoch 7, 30% at epoch 8, then 60% with every 3rd epoch at 30% |
| *Slide FT* | `11:4:30:8:2` | for a full fine-tune, which counts rotations instead of epochs |
| *Slide Muon* (3.7.1) | `11:7:40:8:3` | for the Muon optimizer: 11% until epoch 7, 40% from epoch 8, every 3rd epoch at 11% |
| *H3 Image 40* (since 3.11.0) | `40` | Fizgig's 40% for MiniMax-H3-Image |
| *H3 Image likeness* | `16.67,75,33.33,75,50,75` | Fizgig's Likeness optimization (shown for MiniMax-H3-Image) |

- **The fifth number** means: after the slide, train at the higher share, with every Nth epoch at the lower one, at half
  the learning rate (those epochs reset the picture's structure without costing likeness). Since 2.24.0, an older
  5-number value follows these rules too.
- **Measured by Fizgig:** `60:7:30:8:3` held likeness about 5 points higher than the older `60:7:30:15:2`.
- **On Muon,** Fizgig has since changed its own default to the *Slide Muon* value: it reports that this stopped hair getting
  darker late in a run. Fizgig tuned it together with a face boost that RulZ AI Trainer does not have, and it has not
  been measured here, so race it before relying on it.
- **Keel and Automagic** set their own learning rate for each weight, so with them the half learning rate has no effect;
  since 2.44.1 the log says so at start.
- **On MiniMax-H3-Image,** which trains only at its 6 fixed noise levels, it is the share of steps at the last level
  (0.232).
- **A list with commas** (since 3.15.0) gives each epoch its own share, the last held to the end, every epoch at the full
  learning rate.
- **The *H3 Image likeness* button** sets its value with the rest of Fizgig's Standard preset: Automagic 4 (Automagic 5
  since 4.159.0, which removed Automagic 4) at 2.5e-4 with its ceiling at 2.5e-4, 0.25 MP and the reference timesteps.
  Fizgig trains it for 30 epochs (a run peaked around epoch 15) and reports its best likeness on three people's sets with
  it; it is not measured here yet.

</details>

<details><summary>Timestep buckets, and smaller pictures on very noisy steps</summary>

- **Timestep buckets** (`timestep_buckets`, from musubi-tuner, since 2.26.0; 0 = off): with N buckets the noise levels
  are cut into N equal slices, and every N steps draw one level from each slice in shuffled order, so no slice is
  skipped by chance (10 free draws cover about 6.5 of 10 slices; bucketed, at least 9).
  - The mix of noise levels is the same as without buckets, with every sampler, shift and clean-end share. A training
    state remembers the order, so a resume continues it. The *reference* sampler is not bucketed. It is a race key.
  - Under *Advanced > Timesteps, loss weighting and gradients* on the Train tab.
- **Smaller latents on high-noise steps** (`high_noise_downscale`, 4.127.0, experimental; 0 = off): once the run is
  past `high_noise_from` of its steps (0.25), a step whose noise levels are all above `high_noise_sigma` (0.5) trains
  on a smaller copy of the pictures (for example 0.875 of the width and height), cached once beside the full-size
  latents.
  - At that much noise the fine detail is drowned anyway, so the step learns the same thing with fewer tokens. The
    paper it comes from (arXiv 2608.04448) reports about 15% less training time on Anima LoRAs with 0.875, at the same
    quality.
  - Steps that need the full size stay full size: audio, reference pictures, likeness losses and alignment, attention
    localising, element boost, LoRA isolation, background thinning (`background_kept`), region watch and steering,
    region class weights, and Keel's face gain above 0. Since 5.24.5 the region sweeps, held-out photos and Keel with
    its face gain at 0 no longer hold a step back.
  - `high_noise_from` is a share of the *planned* steps: planned at 50,000 and stopped at 4,000, a run never gets
    there. Set *Steps* to what you expect to run, or lower the share.
  - Since 5.24.5 the log names the step they start after, then says why the other batches stayed at full size, and
    warns at the start when a setting blocks them for the whole run.
  - Stills only (not image-to-video or clips), and race lanes run in parallel stay at full size. Not raced here yet:
    compare it with a run without it before relying on it.

</details>

## Loss type (`loss_type`)

How the training error is measured. The default, mse, is right for most runs; the others are experimental.

<details><summary>The loss types and loss weighting</summary>

- **mse** (the default): the plain loss.
- **Loss weighting** (`loss_weighting`): `none` (the default), `min_snr` (weights by noise level, from the sigma) or
  `sigma_sqrt`. SDXL refuses `sigma_sqrt`.
- **band** (experimental, from AI-Toolkit, since 2.25.0): splits each error into fine-to-coarse detail bands and drops
  the bands the noise has buried at that step, so very noisy steps stop pushing on details nobody could see. With
  almost no noise it is the same as mse; coarse shapes still train at high noise.
- Band's loss value runs lower than mse's (most at high noise), so the loss chart can't compare the two: judge by
  samples and likeness probes. It is a race key, so race `band` against `mse` on your own data. Under *Advanced >
  Timesteps, loss weighting and gradients* on the Train tab; it works with region weights and loss weighting.
- **Signal correction noise** (`signal_correction_noise`, experimental, from AI-Toolkit, since 5.21.0, off by default):
  mixes a little of the inverted picture into the training noise, so the model learns to push harder toward the
  picture. Start at 0.1; too high can oversaturate or make training unstable. Not yet measured here, so race it against
  0 and judge by samples and probes, not by the loss. Every model except Ostris MGIT.

</details>

## Saving

How often a checkpoint is saved and how many are kept. The final file and the best-likeness file are never deleted.

<details><summary>Checkpoints, training states and resuming</summary>

- **Save every N** (steps or epochs) writes a checkpoint; **Checkpoints to keep** deletes the oldest beyond the newest N (0 keeps
  all). The final file, the best-likeness file and a race's dropped files are never deleted. Since 3.18.0 it counts
  only this run's own checkpoints and states (and those it resumed from), so a job name used again neither deletes
  the new run's saves nor an earlier run's files.
- **Training states** (`save_state`, on by default, keeps the newest 1) let you resume where a run stopped, with the
  best score, patience and likeness scale it had, and with the per-image loss watch's records. Point *Resume from
  training state folder* at a `state_XXXXXX` folder in the job's output. Races and full fine-tunes keep no states.
- **Changing the learning rate on resume.** A resumed run takes the learning rate you set now (with Hull, `hull_rho`),
  at the same point of its schedule, and the log says so (since 4.170.1; before, the saved rate stayed). Automagic,
  Keel and Prodigy + Schedule-Free keep the rate they found.
- **Out-of-memory retries** (3.9.0, default 3, 0 = off): a run that ends because GPU or system memory ran out is
  started again by itself from its newest training state, before the next queued run, and one step lighter if it runs
  out again at about the same point. See [Troubleshooting](RulzTrainer-Troubleshooting#out-of-gpu-memory).
- **How often.** `save_every` and `sample_every` are 250 steps by default. Each can count epochs instead, with its own
  Steps / Epochs choice (since 4.149.0; before, one `every_unit` for all four): `save_every_unit`, `sample_every_unit`,
  `probe_every_unit` and `save_state_every_unit` (`epochs` or `steps`).
  - The Trainer turns them into steps once training starts (the log says, for example, "Saves every 2 epochs = 340
    steps"). A race counts its probes in steps only.
  - An older config's `every_unit` is read as each one's unit.
  - The training maps' *Every N* has its own choice too (`training_maps_every_unit`), and so do the region sweeps
    (`region_sweep_every_unit`, epochs by default).
- **The settings by name:**
  - `save_state_every` (default 0 = the same as `save_every`, and with *Save now*) sets how often a training state is
    saved.
  - `keep_states` (default 1; 0 keeps all) and `keep_checkpoints` (default 0 = keep all) set how many are kept.
  - `resume_state` points at a `state_XXXXXX` folder to continue from.
  - `resume_from` loads only the weights of an exported LoRA file (not for PSOFT; use a state folder).
  - A state trained as another model, network, rank, LoKr factor, OFT block size, DoRA or set of target groups is refused
    unless `resume_force` is on; a different model file or quantization only warns.
- **LoRA file precision** (`lora_save_dtype`: `bf16` (default), `fp16` or `fp32`) is the number format of the exported
  LoRA files.

</details>

<details><summary>Weight noise and the weight average</summary>

- **Weight noise** (`weight_noise`, since 3.55.0, off by default) adds small random noise to the LoRA weights after
  each step.
  - Ported from ai-toolkit-perceptual, whose authors report better likeness and less overcooking on small datasets;
    not yet measured here.
  - Try 0.0125 with mode *relative*; turn on *Keep weight norm* (`weight_noise_bound_norm`) if the weight norm in the
    train log keeps climbing after the loss has settled.
  - Samples can look worse mid-run with it on, so keep frequent saves or the best-checkpoint marker. Not for OFT,
    BOFT, HRA or a fine-tune.
  - The amount runs from 0 (off) to 0.1; `weight_noise_mode` is `relative` (the default: a share of each tensor's own
    size, so a zero `lora_up` gets none until it learns) or `absolute`.
- **Weight average** (`lora_ema`, default 0.98; 0 = off) makes checkpoints, samples and probes use a smoothed copy of
  the weights (the decay is per image). It must be below 1.
- **Weight average in system memory** (`ema_on_cpu`, since 4.61.0: auto, on or off) says where that smoothed copy is
  kept.
  - With *On* it lives in system memory and is averaged on a background thread while the next step trains, with the
    same numbers.
  - *Auto* (the default) does that when the copy is at least 256 MiB (a LoKr factor 8 on Krea 2 is about 0.8 GB) or at
    least 32 MiB when blocks are swapped, so a rank-16 LoRA's stays on the card. *Off* keeps it on the card.
  - A race keeps its averages on the card. The training log's weight average line says where it went and why. Fizgig
    measured about 1 GB less on a 16 GB card this way; not yet run on a GPU here.

</details>

## Post-hoc EMA

Blends the checkpoints a run saved into a smoother LoRA after training, so you can try several blends without training again.

<details><summary>How to use it</summary>

Since 2.26.0 (from musubi-tuner): a smoothed average made after the run from the checkpoints it saved, so you can try
several blends without training again. In the classic UI the section is on the Train tab, after *Seed soup*; in the
new UI it is on the Compare page, under **Average**.

- **Use this job's checkpoints** fills in the job's step checkpoints; any LoRA or LoKr files of one run work. They are
  put in step order.
- **Power (EDM2)** (the default) weights each checkpoint by how far into the run it was saved. **sigma_rel** sets how
  wide the average is: 0.05 to 0.2, smaller leans on the last checkpoints. At 0.15, four checkpoints give the newest
  about 69%.
- **Decay per checkpoint** is musubi-tuner's recipe: the oldest file starts as the whole average and each later one
  is mixed in at 1 - **Decay**. With few checkpoints a high decay leans on the oldest (0.9 over four puts 73% there),
  so the default here is 0.5. **End decay** slides the decay to another value over the files.
- **Average now** saves `<job>_posthoc_ema_<settings>.safetensors` in the job folder and says each file's weight and
  about which step the average sits at. **Rank** sets the result's rank (empty: the checkpoints'; 0: exact).
  Since 2.44.1 it is saved in the checkpoints' own file layout with its own strength; before, it was always saved in the
  default layout, and an average of *peft* or *folded* checkpoints could load at the wrong strength.
- `scripts/posthoc_ema.py` does the same from the command line (its `--beta` defaults to musubi-tuner's 0.95).

</details>

## The Wizard's recommendations

What the Wizard suggests for a person and why, including when it recommends OFT over a plain LoRA.

<details><summary>A person: OFT or LoRA</summary>

**Krea 2.** For a person the Wizard recommends **OFT**, the one confirmed gain in RulZ AI Trainer's tests (one small set,
two seeds; a later race on another set did not repeat it, one seed).

- It is a recommendation, not a starting value: the Wizard starts on a LoRA, because OFT files load in ComfyUI but not
  diffusers.
- OFT has not been tested together with the identity recipe the Wizard turns on, so check the pictures and the copy score.
- With OFT chosen on Krea 2 the Wizard stops recommending LoRA Isolation, which added no likeness there and went over the
  copy limit on one seed; turn it on if other people pick up the subject's face.

**Qwen-Image 2.1.** Start OFT at about half Krea 2's rate; since v2.48.0 the Wizard suggests 5e-5.

- At the same lr, 1e-4, it overtrained (v2.47.3, one run each with AdamW 8-bit and Muon): fast early gains, then the face
  drifted away from the subject, training-photo backgrounds showed up in the test pictures and the copy score passed 0.6 by
  step 200.
- At half the rate, 5e-5 (v2.47.4, AdamW 8-bit), it held the face, was second only to Keel on likeness, and was the only run
  whose full-body test picture kept its framing and the outfit asked for.

**Ideogram 4.** LoKr at factor 4, from community reports; not compared in RulZ AI Trainer.

**Other models.** LoRA for a character: it reached likeness sooner than LoKr in RulZ AI Trainer's tests.

</details>

<details><summary>Rank, learning rate and steps</summary>

Besides memory and speed settings, the Wizard starts a character from rank/alpha 32, AdamW 8-bit and a learning rate of
1e-4. These models start or are advised differently:

| Case | What the Wizard recommends |
| --- | --- |
| Character on Ideogram 4.6 (since 4.147.0) | rank 128, plain AdamW, 1e-5 |
| Character on Z-Image Base (since 4.147.0) | rank 16 at 2e-4 |
| Character on Qwen-Image 2.1 | rank 8 at 2e-4 |
| Character on Ideogram 4 | LoKr factor 4, Automagic 3 from 1e-5 (AdamW 8-bit at 5e-5 with LoRA Isolation on) |
| Character on Anima | rank 16, Muon, 1e-4 |
| Character on FLUX.2 Klein, Z-Image Turbo, the MiniMax H3 models or Ostris MGIT | rank 16 at 1e-4 |
| Full fine-tune | Adafactor at 1e-5 |
| Full fine-tune of FLUX.2 Klein 9B or 4B (since 4.148.0) | Adafactor at 2e-6 |
| Full fine-tune of Z-Image or MiniMax-H3-Image | Adafactor at 5e-5 |

- **No rate** for automagic3, automagic5, keel5, keel5_fb, keel3 or keel3_fb, which set their own.
- **No rank or alpha** for LoKr or a fine-tune.
- **Steps:** about 100 epochs on most models, counting repeats and crop images. Some models have their own count, and since
  4.146.0 a style's steps are kept inside a range per model (Krea 2 1000 to 1500, MOSS-Image 1000 to 2000, for example).
  The Wizard gives the reason beside each recommendation.
- **One GPU** for a fine-tune or block swap, since neither runs data parallel.

</details>

<details><summary>Styles: CAME, and the noise levels</summary>

- **Noise levels:** the `logsnr` noise mode for a style.
- **Optimizer:** since 4.61.0 a style trains on **CAME at a fixed 5e-5** on MOSS-Image, Anima, Qwen-Image 2.1, FLUX 3 Klein,
  Krea 2, Z-Image Turbo, SDXL, MiniMax H3 Image and MiniMax H3, after Fizgig's Style presets.
- **The evidence:** on an 8-picture papercut set, Muon at 5e-5 learned no style on MOSS-Image in 50 epochs while CAME had it
  by epoch 20, and on H3 Image and H3 CAME brought people into the style where Automagic v3 left them nearly photographic.
- **Z-Image Base** keeps Muon at 1.5e-4, where CAME learned no style. Other models keep their earlier style picks.
- **Not compared:** Fizgig compared CAME with Muon and Automagic v3, not with AdamW8bit (the Wizard's earlier style
  pick), and CAME has not run on a real model in RulZ AI Trainer yet.

</details>

## Samples

The preview pictures made during training. Most models that have a fast turbo LoRA use it, so they render in a few
steps. A new setup on Ideogram 4 or SDXL starts without it.

### Preview recipe: Fizgig or Classic (5.32.0)

A new setup renders its samples and likeness probes as Fizgig renders its previews: the same models, LoRAs, strengths,
steps, CFG and sampler. **Setups you saved before 5.32.0 and resumed runs keep rendering as they did** (*Classic*).
Change it with **Preview recipe** in the Samples settings.

| Model | What renders the previews and probes | Steps | CFG | Probe size |
| --- | --- | --- | --- | --- |
| MOSS-Image | the model with its turbo LoRA at 0.6 and Fizgig's SFT look LoRA at 1.0 (a new download, on Base) | 8 | 2 | 1024 |
| Krea 2 | Raw with its turbo LoRA at 0.7 | 10 | 1 | 1024 |
| Qwen-Image 2.1 | its turbo LoRA, as before | 8 | 1 | 1024 |
| MiniMax H3 | larryvrh's turbo LoRA v4 at 0.75 (a new download) | 6 | 1 | 768 |
| SDXL | the model itself, no turbo LoRA, DPM++ 2M SDE Karras (Euler on a zero-terminal-SNR model): slower than before | 30 | 3 | 1024 |
| Anima | Anima Turbo as the sampling model (a second model to download) | 10 | 1 | 1024 |
| Z-Image Base | Z-Image Turbo as the sampling model (a second model to download) | 8 | 1 | 1024 |
| FLUX 3 Klein Base | the distilled Klein as the sampling model (a second model to download; gated: accept its license on Hugging Face first) | 16 | 1 | 1024 |
| Z-Image Turbo | the model itself; a new setup now gets its own values (before: 30 steps at CFG 4) | 8 | 1 | 1024 |
| FLUX.2 Klein 9B, FIBO 2.0, Ideogram 4.6, MiniMax-H3-Image | as before; only the probes change, to the samples' steps and CFG | | | 768 (Klein 9B), 2048 (H3-Image), 1024 (the others) |

- Do not compare likeness scores between the two recipes: the pictures are made differently.
- Changing the recipe moves only the values that are still the other recipe's. Values you typed stay.
- Models that are not listed render the same under both.
- Run on the real models (short test runs on a rented A100): SDXL, MOSS-Image, MiniMax H3, Z-Image Base, Anima and Krea 2 render clean samples. Not tested: FLUX 3 Klein on the real model, 16 GB cards, and the same picture side by side with Fizgig's.

<details><summary>Turbo LoRA and sampling LoRA</summary>

The files and values below are the Classic ones.

Samples and probes use each model's own **turbo LoRA** by default, where it has one, so they render in 4 to 12 steps
(see [Getting started](RulzTrainer-Getting-started#which-model)), at an aspect ratio and a resolution in megapixels
that you choose. Ideogram 4 is the exception: a new setup starts with its turbo LoRA off, because community reports say
it spoils character LoRAs. Turn the turbo LoRA off in the Samples settings to sample the plain model with its full steps and
guidance.

When you train on a Turbo model (Krea 2 Turbo, Qwen-Image 2.1 Turbo) or sample with one, no turbo LoRA is added: the
model is already distilled, and a second distill would make the previews differ from how the LoRA is used.

**Models with no turbo LoRA:** FLUX.2 Klein 9B and 4B, FLUX 3 Klein, Ideogram 4.6, P-H3-Image, MiniMax-H3-Image, PAN 2,
Wan 2.2 TI2V-5B, Z-Image, Anima and Ostris MGIT. FLUX.2 Klein 9B had one until 4.170.3; its previews now render on its
distilled model.

A **Sampling LoRA** (`sample_lora`, since 2.27.0) is added to previews only; it is never trained or saved. On **auto**
(the default), MOSS-Image Base previews get Kijai's SFT LoRA (`Kijai/MOSS-image_experimental`,
`moss_image_sft_lora_blocks_21_to_49_rank_512_bf16.safetensors`, 1.16 GB): it is SFT minus Base, so at strength 1 the
samples show how the LoRA looks on SFT.

It is not added on SFT, when you sample with a separate model, on other models, or for a full fine-tune. Choose
**None** to preview plain Base, or **A LoRA file** for another one (Kijai's full rank-512 version covers every block);
**Sampling LoRA strength** sets its weight.

A **Guidance LoRA** (`guidance_lora`, since 5.30.0, Ideogram 4 only) is on only in the pass without the
prompt, which previews with a CFG above 1 take besides the pass with it.

- **Why:** Ideogram answers that pass with a second, unconditional model. The Trainer has one model, so the model you
  train answers it, and previews can look distorted while the LoRA is fine.
- **Ostris' unconditional LoRA** (`auto`, 109 MB, downloaded; Ideogram's non-commercial licence) brings the pass closer
  to Ideogram's second model. **A LoRA file** takes one of your own.
- Since 5.31.0 it is set to Ostris' when you pick Ideogram 4. Choose **None** to switch it off. A saved configuration
  keeps its own choice, and has none if it was saved before this setting existed.
- It is never on in the pass with the prompt or in training, and it is not saved.
- It is an approximation: ostris says the full unconditional model likely gives better results.
- It changes previews and likeness scores. Do not compare the scores of a run with it and one without.
- The likeness reward stage renders its own pictures without it.
- On a GPU (27 Dec 2026, base model, 6 prompts, 2 seeds, 20 steps, CFG 7) the pictures came closer to those with Ideogram's real second model in 8 of 10 pairs. Not tried with a trained LoRA.
- Write Ideogram 4 sample prompts as full JSON captions. A plain sentence can give a grey *Image blocked by safety filter* card on the base model, whatever it says: every plain prompt tried on 27 Dec 2026 did, a mountain lake too. Full JSON captions (style, background and elements filled in) gave pictures for most of the same prompts, not all.

</details>

<details><summary>MiniMax-H3-Image: INT8 attention, speed boost, big renders and the sampler</summary>

**INT8 attention in samples** (`sample_int8_attention`, 4.32.0, off by default) is for MiniMax-H3-Image: its int8 file
asks for INT8 attention in every block, and ComfyUI uses it.

With the switch on, samples and probes use the same kernel (from the `comfy-kitchen` package; since 4.91.0 the Linux
installer and so every vast.ai rental install it, running rentals at their next Update; on Windows
`pip install comfy-kitchen`) in the layers the file names, so a preview is closer to the same seed in ComfyUI (Fizgig
measured 22 dB without it and 27 dB with it).

Training is unchanged. If the package or a suitable GPU is missing, or the kernel fails, previews use normal attention
and the log says so once. Not yet compared against ComfyUI here.

**Speed boost in samples** (`sample_speed_boost`, 4.39.0, off by default) is also for MiniMax-H3-Image. The first
steps of each training sample (2 of the usual 6) render on a latent half as wide and half as high. The latent is then
grown to full size, with fresh noise in the new fine detail, and the remaining steps run at full size.

The early steps only settle the coarse shapes, and a half-size step costs about a quarter of a full one. Only training
samples are boosted: likeness probes, self-training pictures and LoRA tests always render at full size, and other
models ignore the switch (the log says so once). Off, samples are exactly what they were.

The approach comes from SPEED (Spectral Progressive Diffusion), as used by the ComfyUI node LC Speed Boost and by
Fizgig. **Not yet timed or compared on the real model.**

**Big renders, saved smaller** (4.81.0). Community reports say MiniMax-H3-Image is tuned for 16 MP pictures (about
4096 x 4096) and renders badly at 1 MP and below. When you pick the MiniMax-H3-Image family, the Train tab moves the
sample size to 16 MP, the probe size to 2048 and *Save samples at 1/n size* (`sample_downscale`) to 2, unless you had
already changed them.

Samples and likeness probes then render big and are saved (and probes scored) at half the width and height, each pixel
the average of a 2 x 2 block: 4096 becomes 2048 for samples, 2048 becomes 1024 for probes. The setup Wizard recommends
the same. `sample_downscale` takes 1 to 4 and works for every model; 1 saves pictures as rendered.

Big renders take longer: about 11 to 15 seconds a picture on an RTX 5090 at 16 MP (community figure). The LoRA tester
renders at the sample size without the downscale.

**Step count.** MiniMax-H3-Image is distilled for 6 steps. When samples or probes use another count, the log warns:
other counts read its schedule at in-between points, and Euler overcooks.

**Sampler (H3 Image)** (`sample_sampler`, 4.81.0, Euler by default). *LCM* takes the clean picture the model predicts
at each step and puts it back at the next noise level with fresh noise, at a strength that goes from
`sample_lcm_noise` (0.95) on the first step to `sample_lcm_noise_end` (0.90) on the last.

Community users find it less "crusty" than Euler, but softer, and it can change the composition. Euler renders exactly
as before. The 16 MP default and the LCM option come from community reports; **neither has been measured on the real
model here.**

</details>

<details><summary>The settings by name</summary>

Each model's sampling files belong to it: when you switch models, the WebUI clears a sampling model, turbo LoRA,
sampling LoRA or training adapter whose file name names another model, and **Start** refuses a run that still has one.

| Setting | Default | What it does |
| --- | --- | --- |
| `sample_prompts` | empty | The prompts rendered at each sample round. `{trigger}` in a prompt (4.154.0) is filled in when the run starts: with `trigger_word`, else the first dataset's own trigger, else the first word of the first caption. With none of these it is taken out with the comma beside it. The saved config keeps `{trigger}`. The automatic test, the preset prompts and the default prompts of self-training and the reward stage read the same word. |
| `sample_every` | 250 | Steps between sample rounds. `sample_before_training` (off) also renders at step 0. |
| `sample_width`, `sample_height` | 1024, 1024 | Sample size. |
| `sample_steps`, `sample_cfg`, `sample_shift` | 12, 1.0, 5.0 | The MOSS-Image turbo LoRA's Classic values; a new setup gets the preview recipe's, and each model family has its own. Only MOSS-Image reads the shift. |
| `sample_sigmas` | empty | The exact noise levels the training samples step through, for example `1.0, 0.75, 0.5, 0.25` for 4 steps (from AI-Toolkit; the final 0 is added). While it is set, `sample_steps` and the shift are not used. A list with a value above 1 is read as timesteps from 0 to 1000. Write the numbers with points: a list with decimal commas (`1,0, 0,75`) is refused. The review shows the levels as they were read, and a list that starts below 0.9 gets a warning. Likeness probes, held-out photos, self-training pictures and LoRA tests keep the model's own schedule, so scores stay comparable. Wan 2.2 A14B runs the expert each level belongs to. Not for SDXL, Ostris MGIT and MiniMax-H3-Image. Not tested on a GPU yet. |
| `sample_seed`, `sample_walk_seed` | 42, on | With the walk on, prompt number i uses seed + i; off, every prompt uses the same seed. |
| `sample_negative` | empty | A negative prompt. |
| `sample_skip_layer` | 22 | MOSS-Image's negative-branch skip layer; -1 disables it. |
| `turbo_lora`, `turbo_lora_strength` | `auto`, 1.0 | A LoRA used only while sampling: `auto` is the model's own, empty means none, or a `.safetensors` path. Since 4.63.0 a path that is no longer on disk stops Start. |
| `turbo_lora_2` | `auto` | Wan 2.2 A14B: the low-noise expert's Lightning LoRA (`turbo_lora` is the high-noise one's). |
| `sample_lora`, `sample_lora_strength` | `auto`, 1.0 | The Sampling LoRA described above. |
| `guidance_lora` | empty | The Guidance LoRA described above (Ideogram 4 only): empty means none, `auto` is ostris' unconditional LoRA, or a `.safetensors` path. |
| `training_adapter`, `training_adapter_strength` | `auto`, 1.0 | The training adapter described under [Adapter](#adapter). |
| `sample_model_path`, `sample_model_quant` | empty, `auto` | A different model that renders the samples and probes (a `.safetensors`, a diffusers folder or a repo id), and its quantization (`auto`, `none`, `int8`, `int8_convrot`, `nvfp4`). |
| `remote_render` | `auto` | `auto` or `off`: a run on a rented instance hands samples and probes to a render helper on your PC when one is connected; nothing happens without a helper. Not in a race, a fine-tune or with several GPUs. See [Cloud and remote](RulzTrainer-Cloud-and-remote). |

</details>

<details><summary>Prompts that follow your trigger word, and recipes</summary>

- **The prompts the app wrote follow the trigger word** in the Wizard and on the new UI's Train page: the Identity
  preset's two probe prompts and the suggested sample prompts. They change when you type the word, when you set it on a
  dataset, and when you pick another dataset.
  - A prompt you wrote or edited is never changed. The Train page also leaves the prompts of a config you loaded, of a
    run you run again and those **Suggest prompts** wrote. The Wizard changes such a prompt only while it reads word for
    word as the app wrote it.
  - Before 5.29.0 only the **Trigger word** box did this, and only for the probe prompts.
- **Suggest prompts** in the new UI reads a dataset's trigger word too, as the Wizard's button does.
- **A recipe of your own** keeps `{trigger}` where a prompt or a crop caption names your trigger word.
  - Applying it writes the new run's word in the probe, self-training and reward prompts ("the character" while there is
    none, with a note if you wrote the prompt yourself). In your own sample prompts and crop captions `{trigger}` stays,
    and the run fills it in when it starts.
  - A recipe saved before 5.29.0 holds the word itself. It is replaced when at least two of the prompts the app
    wrote in it name the same word. If not, its prompts stay as they were saved, and a note lists the ones that may
    still name the last subject.

</details>

## Training maps

Pictures that show where on your training images the LoRA is learning (face, hair, background) instead of just a loss
curve. Experimental, off by default.

<details><summary>Settings and schedule</summary>

**Training maps** (`training_maps`, since 2.47.0, experimental; off by default) show *where* on a picture the LoRA is
learning, not just how the loss curve moves. It is a port of Fizgig's training maps (Apache-2.0). Turn it on in the
Train tab's **Training maps** section (in the Likeness group; in the new UI it is under **Previews and saving**).

| Setting | Default | What it does |
| --- | --- | --- |
| `training_maps` | off | Capture maps during training |
| `training_maps_images` | 3 | How many training pictures to watch (1-12). Each dataset gets at least one, plus one LoRA Isolation pair if the run has them; close-up crops are skipped |
| `training_maps_every` | 0 | Steps (or epochs) between captures; 0 means once per epoch |
| `training_maps_every_unit` | steps | What `training_maps_every` counts: `steps` or `epochs` (since 4.149.0) |

A capture runs before the first step (the baseline), on the schedule, and at the last step. Each picture is checked at
noise levels 0.25, 0.5 and 0.75 with the same noise every time, so between captures only the LoRA has changed. The
captures go to `training_maps/` in the job folder (`maps.jsonl`, `probes.json` and one JPEG per picture), and a resumed run
adds to them.

</details>

<details><summary>Reading the maps</summary>

The **Training maps** tab follows the current job, or opens any job folder. Pick a picture, a map and a noise level
("All levels" is the mean of the three), then drag the slider or press Play to go through the captures:

| Map | What it shows |
| --- | --- |
| Learned since the start | Where the loss has dropped since the baseline (green) or risen (magenta) |
| Not learned yet | Where the prediction is still far from the target |
| Where the LoRA acts | How much the prediction changes with the LoRA on versus off. Not drawn for a full fine-tune |
| Trigger word | Where the trigger word gets the model's attention; with several trigger words each also has its own map |

Green on the subject in *Learned since the start* is what you want. A *Trigger word* map that lights up a watermark,
the background or a recurring object means the trigger is binding to that instead of the subject.

With *Learned since the start*, the **Learned, measured as** list (3.7.1) picks how it is counted:

| Choice | What it shows |
| --- | --- |
| Amount (the default) | How much error has gone. The part that learned most sets the colours, so a part with little to learn (a plain wall, a plain sweater) stays pale even when it is nearly done |
| Share of its own start | How much of each part's own starting error has gone: how far along each part is, whatever it started at |
| Share, same scale for every run | The same share on one fixed scale (full colour = half of the starting error gone), so two runs or two epochs compare by eye |

The *Trigger word* map is coloured from its quietest area up (3.7.1). On some models, and with long captions, a new
word's attention is spread almost evenly, and counted from zero the whole picture came out one colour. The map now
shows where the word gets more attention than elsewhere, not how much it gets in all.

To fetch a cloud run's maps: `python scripts/vast/rulz_remote.py pull JOB --what maps` (since 2.47.1).

The captures only watch: no gradients, the model's random state is put back afterwards, the weight average is used as
for samples, and compiled blocks run uncompiled while capturing. If a capture fails, the maps switch off for the rest
of the run and training carries on. Maps are off in a configuration race.

</details>

<details><summary>Measured on two real runs</summary>

Measured on two real runs (since 2.47.2), both a rank-32 LoRA at 0.25 MP with `torch.compile` on, one RTX 5090, a
set of 62 photos, 2000 steps and 34 captures of 3 pictures:

| | Krea 2 Raw int8, short captions | Qwen-Image 2.1 int8, long captions naming the clothing |
| --- | --- | --- |
| Time per capture | about 2.2 s (4.5 s the first) | about 2.5 s (4.5 s the first) |
| Share of training time at one capture per epoch | about 6% | about 9% |
| Memory beyond training's own peak | none seen | none seen |
| Recompiles of the compiled blocks | 0 | 0 |
| `maps.jsonl` | 7.9 MB | 8.2 MB |
| Loss over the watched pictures by step 2000 | down about 20% | down about 15% |

On both, *Where the LoRA acts* grew from the face and hair outwards. On Krea 2 with short captions the *Trigger word*
map sat on the clothing more than the face throughout, and the full-body probes' clothes moved towards the set's dark
tops.

On Qwen-Image 2.1 with long captions it sat on no one part and was much weaker: one word among about 60 caption tokens
takes a smaller share of the attention. So compare where it points within one run, not its values across caption
lengths or models. Not yet run on FIBO 2.0, MiniMax H3, FLUX or a fine-tune.

</details>

## Run report

A summary picture and a longer PDF of a finished run: settings, scores, best checkpoint and sample pictures.

<details><summary>How to make one</summary>

**New in v3.5.0.** A report of a training run: one **summary picture** to look at or pass on, and a longer **PDF**.

- **When a run ends:** switch on **Run report when training ends** (classic UI: Train tab, Saving & samples; new UI:
  Previews and saving; `run_report`). Both files are written into the run's folder, under `report/`. It takes about
  half a minute and cannot fail a run.
- **For an earlier run:** on the **Previous Runs** tab, tick the runs and press **Make report**. This works while the
  run's job folder still holds its files; a later run with the same job name replaces them.
- **From a terminal:** `python -m rulztrainer.runreport output/<job>`.

Since 3.41.0 the [Fleet tab](RulzTrainer-Cloud-and-remote#run-reports-on-the-fleet-tab-3410) makes reports too.

A part whose files are missing is left out. The report holds your dataset photos and probe pictures; it is written
next to the run and sent nowhere. An install from before v3.5.0 needs `pip install matplotlib` once.

</details>

<details><summary>What is in the picture and the PDF</summary>

The **summary picture** shows the settings, the time and the best score, the likeness scores over the run, and the
**probe pictures at up to six points of the run** with the same seeds in every row. The best checkpoint's row is
framed in gold, and the top-scoring picture of each row is outlined, each with its own score under it.

Below that are examples of the dataset, the training maps, and a short list of results: the best checkpoint, lost
framing, a rising copy score, near-duplicate photos and a race's winner.

The **PDF** adds every setting that differs from the defaults, a table of every probe, the loss, every probe step's
pictures with their scores, the region sweeps, a race's configurations, 24 dataset photos with three captions, the
maps at three points of the run, the saved files, and the warnings and errors from the log.

</details>

<details><summary>Region sweeps in the report (3.41.0)</summary>

When the run had [region sweeps](#region-sweeps-and-held-out-photos), the
summary picture's sweep chart shows the gap between training and held-out photos (in points) for each region, and the
PDF adds:

- **Region sweeps:** the latest sweep in words, the gap chart, and one chart per region with the training photos solid
  and the held-out photos dashed.
- **Region sweep table:** every sweep's training and held-out numbers for each region.
- **Region watch contrast:** with [region watch](#region-watch) on too, the region watch line and each picture's
  background and clothes contrast against the subject, beside the sweep's values.

The results list notes a region whose gap grew by 15 points or more and ends at 15 or more: the model may be
memorising that region of the training photos rather than learning it. After a resume that had to take a new
baseline, the gap is counted from the new baseline. Region files that are torn or edited by hand are left out.

</details>

## Probe prompt presets and the prompt check

Ready-made test prompts for the likeness probes, and a check that warns when the LoRA stops following the prompt's
framing (a full-body prompt coming back as a portrait).

<details><summary>How the prompt check works</summary>

**New in v3.2.0.** A LoRA that trains too long on its photos stops following the prompt's framing: a full-body prompt
comes back as a portrait, and the likeness scores do not notice. The **prompt check** reads the framing of every probe
picture (a close face, waist-up, or the body at least down to the hips) and compares it with the same picture before
training. The log and the Monitor then say how many pictures are still on-prompt.

- **What counts as a headshot** (stricter since 4.73.0). The largest face must be at least 34% of the picture's
  height, with at most one face height of picture below the chin.
  - A big face with the chest in frame counts as waist-up, so a headshot prompt that comes back chest-up is
    off-prompt.
  - Measured on a race's face probes: the space below the chin was 0.30 to 0.95 face heights on every
    head-and-shoulders picture and 1.01 to 1.73 on every chest-up one, and the untrained models' headshots in 111
    earlier runs never went over 0.76.
  - Before 4.73.0 the face's size alone decided. The dataset check sorts photos by the same rule.

</details>

<details><summary>Presets, extra prompts and the settings that act on it</summary>

- **Presets.** Under the probe prompts on the Train tab, pick a ready-made prompt from a list. It is written with your
  trigger word and the **Subject** you type (for example "a young woman with long dark brown hair"). There are eight:
  the two short ones the trainer always used, two headshots, three full-body prompts and one waist-up prompt. Your own
  prompts still work; the check guesses what they ask for from words such as "full-body" or "headshot", or you choose.
- **Presets of your own** (since 3.25.0). The bookmark button beside each preset list saves the probe prompt above it
  under a name you give, with what it should show. Your trigger word and subject are kept as placeholders, so a later
  run fills in its own. Your presets are listed after the built-in ones, marked *(yours)*; the delete button beside the
  list removes the picked one. They are kept on the machine running the WebUI, so every browser sees them.
- **Extra prompts to check.** More presets can be rendered and checked at every probe without changing the likeness
  score. Each one adds render time to every probe.
- **Compared with the untrained model.** A picture counts as drifted only if the base model drew the framing right
  before training and the LoRA no longer does, so a prompt the base model ignores cannot count against the LoRA.
- **No new best under this share on-prompt** (`likeness_best_min_kept`, experimental). A probe that has lost its
  framing cannot set the best checkpoint. Without it, a best can rest on a body score from the last two pictures that
  still show a body.
- **Drop one that leaves the prompt** (`race_drop_drift`, experimental, in a race). A configuration whose pictures
  stay off-prompt for two probes in a row is dropped; the last one never is. For racing seeds, turn "Drop the lowest"
  off and set it to 0.5.

</details>

<details><summary>What was measured</summary>

**Measured** on three runs of a Qwen-Image 2.1 fine-tune that differed only in their seed: one lost every full-body
picture by step 1600, one by step 2000, and one kept all eight to the end, while the face probes stayed headshots in
all three.

A fourth seed, run later, also lost all of them by step 1600, so one seed of four kept its framing; and half the
learning rate on the first seed lost them at the same step, all at once. Replayed as a race, the two that drifted
would have been dropped and the third would have won. The thresholds were set on those same pictures.

The two experimental settings are tested in code only and have not yet decided a real run. The check sees framing and
the number of faces, not clothing or setting.

</details>

## Trigger-off pass and probe framing

Two extra readings on the test pictures: how much of the look shows without the trigger word, and how often a
full-body prompt really gets a full body.

<details><summary>How the two readings work</summary>

**Trigger-off pass** (`training_maps_trigger_off`, with Training maps on). Each map picture is also run with the
trigger word taken out of its caption.

A new map, *Where the LoRA acts without the trigger word*, shows what the LoRA changes when it was not asked for, and
the log gives one number per capture, the **bleed**: how much the LoRA acts without the trigger word compared with
when it is there.

Near 0 means the LoRA is tied to its trigger word. Near 1 means it acts the same whatever the caption says, which is
how a LoRA ends up changing every person the model draws. It makes each capture take roughly twice as long.

**Probe framing.** When the full-body test picture comes out as a head-and-shoulders shot, the body score used to show
only as missing. The log now says how many of a probe's pictures that happened to (for example
`5 of 8 renders show no measurable body`).

The optional setting `likeness_curriculum_framing` (0 = off, next to the face/body curriculum) lets the curriculum
react: pictures without a body count against the body, so training leans towards the full-body photos instead of
carrying on with an out-of-date body score.

</details>

<details><summary>What the first real runs showed, and lost pictures in the body score</summary>

Two readings added in v2.52.0, first run on a real model in November 2026 (a Qwen-Image 2.1 fine-tune):

- **The framing count worked.** It read 2 of 8 full-body test pictures without a body at step 600, 4 at step 1000 and
  all 8 from step 1600, a thousand steps before the body score itself went missing. When only a few pictures still
  show a body, their score can lift the combined likeness, so look at the count before trusting a late best.
- **The bleed number told nothing with long captions.** It stayed at 0.98-0.99 for the whole run, because captions
  that describe the person read almost the same with or without the trigger word. Expect it to mean something only
  with short captions.
- `likeness_curriculum_framing` has still not been run.
- **Since v3.4.0 a lost picture counts against the body score** (`likeness_framing`, "Lost body renders count as zero"
  next to the best-checkpoint settings, on by default).
  - A full-body test picture that no longer shows a body counts as zero, compared with how many showed one at the
    first probe, and one picture's score stops at the top of the scale.
  - Before, the body score was the average of the pictures that still showed a body, so the last few of them could set
    the best checkpoint: that happened in 8 of 9 test runs.
  - Fed through the new rule, the same test pictures put those best checkpoints at steps 400 to 1200, not 1400 to
    2000, and left the one run that kept its framing unchanged.
  - Early stop, the learning-rate control, race scores and the face / body curriculum read the same body score, so
    they follow. Turn the switch off for the old score.
  - The rule was replayed on recorded pictures; it has not yet decided a real run.

</details>

## Region watch

Reports how far each part of your pictures (face, hair, skin, clothes, background) has been learned.

<details><summary>What it reports</summary>

**Region watch** (`region_watch: true`, Train tab next to the loss watch, v2.49.0) reports how far each part of your
training pictures has been learned: **face, hair, body skin, clothes and background**. On its first real runs
(November 2026, a Qwen-Image 2.1 fine-tune) it **added no time to a step** and ranked the parts the same way the
sweeps did, face first and background last.

Its numbers jump from epoch to epoch, though, so use it as a free first look and read the
[sweeps](#region-sweeps-and-held-out-photos) before acting on anything.

Every training step already knows how wrong the model was in each small square of the picture. The watch splits that
by what is in the square (it finds the parts of each picture once, before training), so it adds no training time and
changes nothing about training. Once an epoch the log and the Monitor show:

- **Learned per region:** for example `face 37%, background 15%`, the share of each region's starting error that is
  gone. A face well ahead of the background is the healthy pattern. The background catching up means the photos
  themselves are being memorised. The numbers read a few points low, because the model already learns during the first
  epoch, which is used as the starting point.
- **Contrast per picture** (a table, lowest first): how a picture's background (or clothes) is doing against the person
  in the same picture, compared with that picture's own start. `1.00` is as at the start; under 1 means this picture's
  background is being learned faster than its subject. Each picture is read once per epoch at a random noise level, so
  this is a smoothed trend, not a measurement.

It needs MediaPipe (as body likeness does) and turns itself off with a log line without it. It is off in a
configuration race. Very small regions (a face on a small full-body shot) are not read. A resumed run picks its
numbers up where they were.

</details>

## Region class weights and region steering

Experimental: train some parts of the picture harder than others, or steer by region. In the first measurements
neither helped.

<details><summary>Class weights: `region_class_weights`</summary>

Both are **experimental** (v2.50.0), off by default, on the Train tab next to the region watch, and use the same split
of each picture into face, hair, skin, clothes and background.

**Region class weights** (`region_class_weights`) is the simple one: you give each part a fixed importance for the
whole run, for example `face=3, hair=1.5, skin=1.5, clothes=0.5, background=0.3`. A part you leave out stays at 1, and
0 ignores it altogether. It cannot be combined with the identity recipe's own region-weighted loss.

</details>

<details><summary>Region steering: `region_steer`</summary>

**Region steering** (`region_steer`) adjusts those importances by itself, once an epoch, from what the region watch
reads. Each rule has its own setting, and 0 switches that rule off:

| Rule | Setting | What it does |
| --- | --- | --- |
| Cap | `region_steer_cap` (0.6) | Looks at all pictures together. The background and clothes may be learned at most this share of what the person has been learned. Past that, they are turned down in every picture. |
| Ahead | `region_steer_ahead` (0.7) | Looks at one picture at a time. If its background (or clothes) is learned well ahead of the other pictures', it is turned down in that picture only. |
| Boost | `region_steer_boost` (0 = never) | Raises a face, hair or skin that lags the rest of the person, up to this value (1.5, say). Off by default: a part that stays hard is often a bad picture, and raising it trains harder on that. |
| Background prior | `region_steer_prior` (0) | While the background is past its cap, also pulls the background back towards what the untrained model would draw. Costs one more model call per step while it acts. |

Shared limits: which parts may be turned down (`region_steer_regions`: background, clothes or both).

- The lowest importance (`region_steer_min`, 0.3; 0 lets a part be ignored completely).
- How far a value moves per epoch (`region_steer_step`, 0.2).
- How hard a rule pulls (`region_steer_strength`).

What is taken from one part goes to the rest of that picture, so turning the background down makes the person count
for more. Steering only ever turns the background and clothes down by itself; nothing is raised unless you set the
boost. It waits until the person has been learned a little, is off in a configuration race, and works with every
optimizer, Keel included. The Monitor's Region watch table shows each picture's current values.

</details>

<details><summary>What the tests showed</summary>

**First measured in November 2026, one run each, and neither helped** (a Qwen-Image 2.1 fine-tune, 59 training
pictures and 3 kept out of training, 2000 steps, compared with the same run without them):

- **Class weights** with the face at 3 and the background at 0.3 made the model fit the training faces much faster
  (47% of their error gone against 30%), but it did **worse on the photos it had not seen** (7% against 12%), lost
  the full-body framing 200 steps sooner, and scored the same on likeness. It memorised faster.
- **Region steering** at its defaults made **no measurable difference**. Its adjustments were mild (clothes turned
  down to about 0.82 on most pictures), and no single picture ran far enough ahead for the per-picture rules to act.
  Reading the training steps, it switched on and off for its first few epochs; reading the sweeps steadied it.

**Five more runs the same day** put numbers on how much two runs differ by chance. Four runs of plain training that
differed only in their seed agreed within about half a point on these readings. Against that:

- **Both fixed weightings ended clearly worse** than every seed, including one that only turned the background down
  to 0.3 and left the face alone. What is taken from the background goes to the person, so the training faces are
  still fitted harder.
- **Both steering runs sat inside the spread of the seeds**, so steering had no effect.

No benefit is claimed for either, and the defaults are still a first guess.

To judge it, compare a run with steering, a run with fixed class weights, and a run with neither, more than once each:
two runs with identical settings have differed by up to 15 points here.

</details>

## Element boost (4.32.0)

Experimental, off by default: early in the run, puts extra weight on the face and hair so the likeness comes in sooner.

<details><summary>How it works</summary>

**Element boost** (`element_boost`, off by default) is a port of Fizgig's feature of the same name.

- Early in the run it weights the loss on the face and hair (`element_boost_areas`, default `face,hair`; `skin` can be
  added) by `element_boost_weight` (9).
- It works in stretches, 3 boosted, then 1 normal (`element_boost_cycle_on` / `_off`), until epoch 12 or batch 600,
  whichever comes first (`element_boost_until_epochs` / `_steps`).
- Each picture's weights are scaled to average 1, so the loss keeps its size; only where the weight sits changes.
- The schedule counts batches, as Fizgig does: with gradient accumulation 4, the 600-batch end is 150 optimizer steps.
  The epoch length is fixed when the run starts, and a resumed run continues the schedule where it was.
- Only buckets of at least 0.75 MP (750,000 pixels) are boosted. In a smaller picture a face is only a few patches
  wide, and boosting it teaches pixelation (Fizgig's finding; runs here also found fixed region weights hurt at
  0.25 MP). A run with mixed sizes boosts only its large buckets; **Start** warns when no size reaches 0.75 MP.
- Regularisation pictures, side-by-side pairs and pictures with no face are never boosted.
- It cannot be combined with region weights, region class weights, Hull's region parts or region steering, which
  weight the same loss, nor with a parallel race.

Not yet run on a GPU: whether it helps likeness here is unknown.

</details>

## Region sweeps and held-out photos

Experimental: tests which picture regions matter for likeness, scored against photos the LoRA never trained on. The
most useful of the region settings so far.

**On the Monitor** (since 4.112.0): **Details** shows the held-out photos as thumbnails under the held-out charts,
each with its file name and how much of its own starting error (face, hair and skin) is gone at its last sweep. Click
one to see it large.

**On a run's page in the new UI** (since 5.24.0): the **Held-out identity** tile on the **Overview** shows the held-out
photos' score for the person (face, hair and skin together) at the last sweep, with the best and its step. 0% is before
training; higher is better. The tile is there only when the run holds photos out. In a race it shows the highest
configuration still in it.

<details><summary>What it is, and why hold photos out</summary>

**Experimental** (v2.51.0). Off by default, on the Train tab below region steering.

The region watch reads each picture once per epoch, at whatever noise level that training step happened to use. That
costs nothing but is a noisy reading. A **region sweep** runs the model again on a picture at three fixed noise levels
with the same noise every time, so the only thing that changes between two sweeps is what the model has learned. Each
picture is then compared with its own first sweep.

**Why hold photos out.** A training picture getting better only shows that the model fits that picture. A photo the
model never trained on getting better shows it has learned the person. The difference between the two is memorising.
The log gives both, per part, after every sweep.

**After a resume from an older step** the sweeps made after that step are dropped, with the best score and the patience
they counted. The region watch drops its later epochs and steering weights in the same way. The log says how many.

</details>

<details><summary>Settings</summary>

| Setting | What it does |
| --- | --- |
| `region_sweep_every` | Epochs (or steps) between sweeps of the training pictures (0 = off). |
| `region_sweep_every_unit` | What `region_sweep_every` counts: `epochs` (default) or `steps` (since 4.149.0). |
| `region_sweep_pictures` | How many training pictures each sweep takes: 0 = all, a number = that many in turn, -1 = none (only the held-out photos). |
| `holdout_images` | Keeps this many photos out of training and sweeps them every time. |
| `holdout_percent` | Since 4.126.0: or keep this percentage of the photos out instead (0 = off, at most 20): at least 10 photos, but never more than a fifth of the set, so a set under 50 photos holds out a fifth. Set one of the two, not both. |
| `holdout_track_best` | Saves `<job>_holdout_best.safetensors` whenever the held-out photos' score for the person reaches a new best. |
| `holdout_patience` | Stops training after this many sweeps without the held-out score rising more than 0.5 points, counted from its last such rise (0 = never). Since 3.35.2 the best checkpoint and the chart's *best* marker follow every rise, however small; only the stop waits for 0.5 points. |
| `region_steer_signal` | With region steering: `sweep` makes its per-picture rules use the sweeps instead of the training steps. |
| `region_steer_holdout` | With region steering and held-out photos: a part that keeps improving on the training pictures but has stopped improving on the held-out ones is turned down in every picture. It may turn the face, hair or skin down. |
| `region_steer_subject_ahead` | With region steering and sweeps of the training pictures (v2.53.0): if one picture's face, hair or skin is learned far ahead of the other pictures', it is turned down in that picture only. A value of 0.7 means "when it has less than 70% of the typical picture's error left". |

</details>

<details><summary>The sweep charts</summary>

**The sweep charts (v3.6.0, split up in v3.6.1).** The Monitor's **Details** view draws every sweep of the run in the
**Region watch** section, against the training step.

- **The gap chart**, on top: for each part, how many points further it has been learned on the training pictures than
  on the held-out photos. One line per part, each in its own colour; the thicker white line is the person as a whole
  (face, hair and skin together). A line that keeps rising means that part is being memorised rather than learned.
  This chart needs held-out photos and sweeps of the training pictures.
- **One chart per part**, under it (face, hair, skin, clothes, background, and the person as a whole): how much of
  that part's starting error is gone, in percent. The coloured line is the training pictures, the grey dashed line
  the held-out photos, and a pin marks the held-out photos' best sweep on the last chart.

Click a name in a legend to hide or show its line. There is nothing to switch on: the charts appear once a run has
made its second sweep.

</details>

<details><summary>Cost, batching and the cheapest settings</summary>

**Cost.** Each swept picture is read at three noise levels. Sweeping every training picture every epoch about doubles
the training time; every fourth epoch adds about a quarter; a few pictures in turn, or the held-out photos alone, add
little.

The cheapest settings that still keep the training-vs-held-out gap: *Pictures per sweep* 8 (the held-out photos are
always all swept, so this is about an eighth of a full sweep on a set of 62), a sweep every 2 or 4 epochs, and, in a
plain run, *Region sweeps on the second GPU*. The form shows this as a hint under the sweep fields.

**Batched and cached (3.53.0, never timed on a real GPU).** The three noise levels of a picture, and pictures whose
latents and text embeddings are the same size, go through the model together, up to 12 at a time. What that saves
depends on the model: most when one picture at a time is held up by the CPU or by block swap, least when the GPU is
already busy with one.

If the GPU runs out of memory, the batch is halved and stays at that size for the rest of the run. The pictures
(latents, text embeddings and the fixed noise) are kept in memory between sweeps, up to 4 GiB, so later sweeps read
nothing from disk. Readings at another batch size can differ very slightly (bf16 rounding); the readings were checked
against the old one-at-a-time code.

</details>

<details><summary>In a configuration race</summary>

**In a configuration race (3.53.0, never run on real GPUs yet).** Both race modes (taking turns, and one configuration
per GPU) give each configuration its own sweep. Each one is measured against that configuration's own first sweep,
follows its own step count and reads its own weights, and every configuration keeps the same photos out of training,
so their gaps compare fairly.

Race sweeps only report: they never stop the run, never save a held-out best, and never feed region steering (region
watch and steering stay off in a race). A sweep that fails turns off only that configuration's sweeps. Race sweeps run
on the training GPU, not the second one.

The Monitor's Region watch section draws one gap line per configuration and has a configuration picker for the part
charts; Fleet, the run report and Previous Runs show them too. The files are `region_sweep.race<N>.json` / `.jsonl`.

**Comparing the racers on the held-out photos (4.115.0).** A race with held-out photos has a section of its own,
**Held-out subject scores**, in the Monitor's **Details** view, in a vast.ai run's details and in the new UI's
**Charts**.

It has one line per configuration: how much of the person's starting error (face, hair and skin together) is gone on
the held-out photos only, at every sweep. Higher is better. Dropped configurations stay on the chart in their own
colour, with "(dropped)" after the name.

</details>

<details><summary>Limits</summary>

**Limits.** A set needs at least 10 photos, and at most a fifth can be held out. The photos are chosen by file name,
evenly through the set, so the same set always holds out the same ones. With two or three held-out photos the score
rests on very few pictures. A held-out photo that nearly matches a training photo is not really unseen.

**A resumed run keeps its held-out photos**, also when photos were added, removed or repaired in between: the training
state names them. One that is gone is not replaced, since every other photo has been trained on. A state from an older
version does not name them, so they are picked again; the log warns when the run's last sweep had held out others.

Not with the resolution step-up, unless *Step up on the held-out photos* (`step_up_holdout`, since 4.141.0) is on: the
held-out photos' score then decides when the resolution steps up and when the run stops, and the sweeps read at the
highest resolution from the first step to the last.

</details>

<details><summary>What the first real runs showed</summary>

**First measured in November 2026** on four runs of a Qwen-Image 2.1 fine-tune with 3 photos held out:

- **This is the most useful of the region settings.** A sweep of 62 pictures took 24 seconds, and runs that trained
  alike read within half a point of each other, where their likeness probes differed by 10 points.
- **The held-out photos showed when learning the person stopped.** What carried over to unseen photos was mostly
  learned in the first 250 steps, peaked near step 950 and then got worse, while the training pictures kept improving
  to step 2000. The face score on the probes peaked in the same stretch. The combined likeness score picked step 1400
  instead, so the checkpoint kept by `holdout_track_best` is the earlier one: compare the two by eye.
- **The steering rule for the gap (`region_steer_holdout`) changed nothing.** Every part of the picture was memorised
  together, so it turned all of them down alike, which leaves their balance where it was.
- **Check the held-out photos against the near-duplicate list** printed at the start of a run. A held-out photo with a
  near-twin still in training reads better than it should.

**Five more runs the same day:**

- **The readings repeat.** Four seeds of plain training agreed within about half a point at every sweep, and all four
  peaked on the unseen photos between steps 700 and 950. Their likeness scores at step 1000 ranged from 48 to 64.
- **Half the learning rate held the level.** At 5e-5 the unseen-photo reading peaked at the same height and stayed
  there to step 2000, the gap to the training pictures was halved, and the face scores on the probes were no lower.
  It is one run, on one seed.
- **Check where the best checkpoint was taken.** In 8 of 9 runs the likeness best was set at a probe where at least
  half the full-body test pictures no longer showed a body. `likeness_best_min_kept` (see
  [the prompt check](#probe-prompt-presets-and-the-prompt-check)) guards against that; it is off by default.
  Since v3.4.0 the body score itself counts lost pictures as zero (`likeness_framing`, on by default), which moves
  those best checkpoints back to where most pictures still showed a body.

</details>

## Block audit (`block_audit_every`, 3.38.0)

Untested on a real model: finds which parts (blocks) of the model carry the likeness by switching groups of them off
in the test pictures.

<details><summary>What it measures, settings and cost</summary>

**Untested on a real model**: unit-tested only, never run on a GPU. It answers one question: which blocks carry the
likeness?

Every N probes, after the normal probe has been scored, the likeness prompts render again once per **block group**
with that group's LoRA switched off (its layers run as the frozen model), at the probe's own seeds, so every score is
paired with the same seed at full strength.

A group's **credit** is the probe's score less the score without the group: what it adds at this point of the run, in
raw points for the face, the body and the gold face (and on the normalized scale as well), plus how many more renders
leave the frame their prompt asks for (the prompt check) when it is off.

| Setting | Default | |
| --- | --- | --- |
| `block_audit_every` | 0 (off) | Audit after every Nth probe (the step-0 baseline is not counted). Needs `probe_every` and `face_refs` / `body_refs`. |
| `block_audit_groups` | 6 | The trained blocks cut into this many contiguous groups of near-equal size (2 to 16); layers in no block (embedders, final layers) form one more group, `other`. |
| `block_audit_seeds` | 0 | Seeds per ablated render, the first of the probe's seeds; 0 = as many as the probe. More than `probe_seeds` adds nothing. |

**Report only.** It changes nothing about training: no learning-rate change, no freezing, and the audit renders feed
neither the likeness controller, the best checkpoint, Keel's probe-gated lookahead nor the patience. A failure turns the
audits off for the rest of the run and training goes on.

**Cost.** Groups x seeds x (face + body) extra renders per audit, logged at the start (6 groups, 2 seeds, both
probes: 24 renders). The images go to `probes/` as `..._audit-g1-s000600_face_0.png`; they are not probe images, so
the Monitor's probe gallery and the run report's probe pictures leave them out.

</details>

<details><summary>Where it is shown, and when it is not available</summary>

**Where it is shown.**

One log line per audit (`Block audit at step 600: g1 blocks 0-9 face +4.1±1.2 body +0.3 | ...`, mean ± standard
deviation of the paired seeds), the Monitor's Region watch section, `block_audit.jsonl` (one line per audit) and
`block_audit.json` (the state, read back on a resume), and a **Block audit** page in the run report: a group x audit
table of the face and body credit, and the Spearman rank correlation of the groups' credits between consecutive audits
(near 1 the groups keep their order, near 0 it is noise).

**Not available** with a race, `probe_async` (it scores weights up to `probe_every` steps old, which the audit's
renders could not be paired with), a full fine-tune, `noise_files` or `soup_files`, or `compile_model: true` (a
compiled block guards on each layer's multiplier; with `auto` the compile turns itself off for the run).

With `sample_model_path` the groups are switched off on the sampling model's copy of the LoRA; the sampling model is
swapped in again for the audit. Two or three seeds make a credit a rough number: read the ranking over several audits,
not one.

</details>

## Learning rate and optimizers

The optimizer decides how big each training step is. The self-tuning ones (Automagic 3 and 5, Keel) find the learning
rate themselves; AdamW and the others use the rate you set.

| Optimizer (`optimizer`) | Learning rate | Good to know |
| --- | --- | --- |
| AdamW, AdamW 8-bit, Adafactor (`adamw`, `adamw8bit`, `adafactor`) | the one you set | AdamW 8-bit is the Wizard's usual pick |
| Muon, NorMuon (`muon`, `normuon`) | the one you set | AdamW's rates apply as they are; NorMuon is untested here |
| CAME (`came`) | the one you set, near 5e-5 | the Wizard's pick for a style on most models; untested here |
| Prodigy + Schedule-Free (`prodigyplus`) | finds its own (the field is 1.0) | untested here |
| Automagic 3, Automagic 5 (`automagic3`, `automagic5`) | finds its own; yours is the start | |
| Keel, Keel (face + body) (`keel5`, `keel5_fb`, `keel3`, `keel3_fb`) | finds its own; yours is the start | Automagic built for character LoRAs |
| Hull (`hull`) | its own step, `hull_rho` | an experiment |

Which optimizer reaches likeness first is not measured yet: race them.

<details><summary>Automagic 3 and 5</summary>

The two Automagics set their own rate (the rate you enter is the start; **Automagic lr groups** `by_type` gives the
text-side, attention, feed-forward and other layers their own rate). A layer that gets its first gradient late, such as a
sound layer when the first clips are silent, starts at the rate the others have reached, not at the rate you entered.

- **Automagic 3** follows the signs of each weight's recent updates.
- **Automagic 5** (`optimizer: automagic5`, 4.159.0) is ai-toolkit's newest: an Adafactor step with each matrix's strongest
  direction rotated out of the way, every tensor's step evened to the same size, and one rate that rises while the gradient
  agrees with the recent moves and falls while it does not. ai-toolkit marks it experimental, and it has not been raced here
  yet.
- **Separate rates by depth** (`automagic_depth_rates`, 4.168.0, off by default since 4.170.0, as in ai-toolkit) gives a
  LoRA two rates, the early and middle layers' and the late layers'.
- **Momentum** (`automagic_momentum`, 4.170.0, 0 = off, `automagic5` only) lets each step follow an average of the last
  updates; ai-toolkit uses 0.9. It is not measured on a real model, so race it against 0 at full length with *Drop the lowest
  after each round* off.
- **Where you see the rates.** The Monitor names them on its *Learning rate* tile and draws each in its *Learning rate* chart
  (4.168.0; also for the `by_type` groups), and the log writes them every 100 steps.
- **The floor, Automagic min lr,** for both Automagics and Keel, is 2e-5 since 3.24.0.
  - It was 1e-8, low enough for the rate to sink until learning stopped, as ai-toolkit users reported on several models.
  - The default floor at or above the start rate drops to a fifth of it (a floor you set yourself holds, since 4.164.0).
  - The log warns once when the rate has sat on its floor for 100 steps.
- **Memory.** Both Automagics keep about 1 byte of state per weight (Automagic 3 at the default **Polarity history** 8;
  Polarity history and Clip threshold apply to Automagic 3 only).
- **With LoRA Isolation** an Automagic or Keel pick trains with AdamW.
- **Automagic 4 was removed in 4.159.0** (ostris took it out of ai-toolkit as not working right). A config or training state
  naming `automagic4`, `keel` or `keel_fb` loads as `automagic5`, `keel5` or `keel5_fb`, and Automagic 4's own settings
  (Sensitivity quantile, Vote, Max lr change, Compile slabs) are dropped.

</details>

<details><summary>Schedules, Adam settings, LoRA+ and the per-image loss watch</summary>

**Schedules (3.36.0).** *LR schedule* is `constant` (the default), `cosine`, `linear`, `rex` or `cosine_restarts`.
`rex` (Chen et al. 2021) stays near the full rate for longer and then drops fast; `cosine_restarts` runs the cosine
fall *Restart cycles* times, jumping back to the full rate each time.

**Final lr share** (`lr_min_factor`, 0 to 1) is where the falling schedules end, as a share of the learning rate (0 =
down to 0, as before); the last update sits one step short of it. **Warm-up share** (`warmup_fraction`, 0 to 0.5)
gives the warm-up as a share of the steps and replaces *Warmup steps* when above 0; *Warmup steps* is always a count,
so 1 means one step.

Automagic and Keel set their own rate and ignore the schedule.

**Adam settings (3.36.0).** AdamW and AdamW 8-bit take **Adam beta 1**, **beta 2** and **epsilon** (`adam_beta1`,
`adam_beta2`, `adam_eps`; 0.9, 0.99 and 1e-8, the values used before). RulZ AI Trainer's beta 2 of 0.99 forgets old
gradients faster than PyTorch's and OneTrainer's 0.999; which is better on these models is not tested, so race the
two. Other optimizers ignore these settings.

**LoRA+** trains the up matrices faster (AdamW-style optimizers only). The **likeness controller** can hill-climb a rate
multiplier for you.

**Per-image loss watch.** It flags images that stop teaching the model and can throttle or exclude them. Since 3.7.1 a
picture is only called *stuck* when it is an outlier of the dataset (`loss_watch_fence`, 1.5; 0 is the old rule) and the
throttle stops at x0.25: late in a run few pictures still improve, and the old rule ended up throttling every hard picture.
A picture that did not come up in an epoch keeps its verdict.

</details>

<details><summary>Muon and NorMuon</summary>

**Muon** (`optimizer: muon`, v2.45.0) steps each weight matrix as a whole: its momentum is replaced by the nearest
orthogonal matrix, so every direction of the update gets about the same step and fine detail does not wait behind the
broad shapes.

It is PyTorch's own Muon update (momentum 0.95, Nesterov, five Newton-Schulz steps, weight decay) with its step size
matched to AdamW's, so **AdamW's learning rates apply as they are** (1e-4 for a LoRA), and the schedule, warm-up,
LoRA+ and the per-image rate work as with AdamW.

It works with LoRA, LoKr, OFT and DoRA and keeps one full-precision number of state per weight (less than AdamW, a
little more than AdamW 8-bit). Fizgig trains every picture model's LoRAs on it since November 2026: level with AdamW
on likeness in its one measured test, sharper detail by eye. A study of Muon on LoRAs for language models found no
gain over Adam.

Measured here once (v2.47.3, Qwen-Image 2.1, rank-32 LoRA): level with AdamW 8-bit on every likeness score at about
twice the time per step, so the Wizard still recommends AdamW 8-bit. In the same test **Keel** led both by 12-15
points, with the best FaceNet face score (one run; its copy score was the highest of the three, 0.61).

Fizgig chose Muon for its fine detail by eye, so try it on your own photos if that is what you are after. Muon's
authors and OneTrainer keep the layers outside the blocks (embedders, timestep modulation, text projection) on AdamW;
RulZ AI Trainer only trains them when `lora_targets` names `embed`, `modulation` or `text_in`, and then warns in the
log (v2.46.0).

**NorMuon** (`optimizer: normuon`, v2.46.0, experimental, **never run in a real training here**): Muon's update still
gives some rows of a matrix much bigger steps than others. NorMuon keeps a running average of each row's step size,
evens the rows out with it and scales the whole matrix back to Muon's step size. OneTrainer's Muon has it on by default.
It costs one more number per row. Race it against `muon` and AdamW 8-bit before relying on it.

</details>

<details><summary>CAME</summary>

**CAME** (`optimizer: came`, 4.38.0, **never run in a real training here**): Adafactor's small state, with each step
scaled by how steady the update has been, from the official implementation (Luo et al., 2023, MIT).

It takes the learning rate as set (the schedule, warm-up and LoRA+ apply as for AdamW), but its steps grow where the
update holds steady, so at the same rate they run larger than AdamW's (4 to 30 times on Fizgig's LoRA-shaped test).
Start near 5e-5, as Fizgig does for its Style presets; the log warns above 1e-4. It costs one full-precision number
per weight, about Muon's size.

For LoRA, LoKr and the other adapter kinds: a full fine-tune refuses it (use adafactor). Since 4.61.0 the Wizard
recommends it for a style on most models (see [The Wizard's recommendations](#the-wizards-recommendations)).

</details>

<details><summary>Prodigy + Schedule-Free</summary>

**Prodigy + Schedule-Free** (`optimizer: prodigyplus`, 4.63.0, **never run in a real training here**): Prodigy finds
its own learning rate, and Schedule-Free replaces the schedule with an average of the weights. The Learning rate is
1.0 (a multiplier on the rate it finds; the box is locked), and the schedule and warm-up are ignored.

Saves, samples, probes, maps and sweeps use the averaged weights; training goes on with its own, and the resume state
keeps those. Options go in `prodigyplus_args` (`key=value` words); the default is Fizgig's recipe
`d0=1e-5 use_orthograd=True eps=None`, with weight decay from the Weight decay field.

Bias correction is left out: in Fizgig it held the rate at its 1e-5 start for a whole 312-step Krea 2 run;
`use_bias_correction=True` puts it back.

`orthograd_per_row=True` (4.155.0) makes OrthoGrad work on each row of a weight matrix on its own instead of on the
whole tensor, so one large row no longer sets the projection for all of them (adv_optm's per-row mode; its author
suggests it for OFT and embeddings; not yet tried on a real run here).

Refused with it: the weight average (`lora_ema`), gradient clipping, races, a full fine-tune, `model_split`,
per-picture and likeness lr control, LoRA+ and OFT scaled rates, weight noise, the reward stage and fused backward.
The Wizard does not pick it.

</details>

### Controlling the self-tuned rate (4.24.0)

Limits for the self-tuning optimizers: the lowest and highest learning rate they may use, where they start, and what
happens when they hit the top.

<details><summary>Min, max, reset and taper</summary>

For Automagic 3, Automagic 5 and every Keel variant, the Optimization section shows one row: **Min lr**, **Start lr**
(the same value as **Learning rate**, step 1 starts there), **Max lr** and **Reset to**, with a **Reset lr at Max lr**
switch, and (since 4.169.0) **Late taper** and **Taper to**. They are race keys; none has been measured on a real run
yet.

**Min lr** (`automagic_min_lr`) is 2e-5 and **Max lr** (`automagic_max_lr`) 1e-3 unless you change them (Min lr must
not be above Max lr); the reset and the Keel pull are off by default.

- **Reset lr at Max lr** (`automagic_lr_reset`): each time the rate reaches Max lr it drops back to **Reset to**
  (`automagic_lr_reset_to`; 0 = the start rate) and training goes on, a saw-tooth. Any value below Max lr works, also
  below the start rate; below Min lr it lands on Min lr. With **Automagic lr groups** `by_type`, only the group that
  reached the ceiling drops (with Automagic 5, only the pool). The log notes each reset and the run's total.
- **Late taper** (`automagic_taper`, since 4.169.0; 0 = off, the default): over the last share of the run (0.25 = the
  last quarter of the steps) the rate falls smoothly from where it is to **Taper to** (`automagic_taper_to`; 0 = Min
  lr), so the weights settle.
  - These optimizers ignore the learning-rate schedule, and a high Min lr keeps their rate up to the last step; this
    is the way down. **Taper to** may be below Min lr, which then comes down with the taper and only there.
  - The optimizer can still go lower than the curve, not above it.
  - Give the run enough steps, because the taper takes learning away from the last ones: in a small synthetic test it
    ended level or about 1% better once learning had levelled off, and clearly behind while the run was still
    improving fast.
  - Not tried on a real model. To race it, turn **Drop the lowest after each round** (`race_drop_lowest`) off: a row
    dropped before the taper begins is judged without it.

</details>

<details><summary>Settings of the Keel lookahead's pull</summary>

- **Pull to lr** (`keel_lookahead_lr_to`, Keel's lookahead): at each pull the rate is set to this value instead of
  multiplied by **Pull lr factor** (0 = multiply as before).
- **Step up resolution at each pull** (`keel_lookahead_step_up`, since 4.126.0): with Resolution step-up and the
  lookahead on, every pull also moves training to the next resolution stage (after any timestep switch of that pull),
  and the usual "probe score stalled" step-up waits for the pulls instead. Not with the lookahead on held-out photos,
  and not with *Step up on the held-out photos* (one of the two steps the resolution up). Ignored (the log says why)
  when the lookahead or Resolution step-up is off.
- **Held-out gain to count** (`keel_lookahead_holdout_band`, since 4.126.0): with **Use held-out photos**, how many
  points the held-out score must rise to count as a gain (default 0.5, as before). 0 counts any rise, so the lookahead
  pulls back only when the score did not go up at all.
- **Pull lowers Max lr** (`keel_lookahead_lock`): after a pull, Max lr becomes the pulled rate for the rest of the run,
  so the rate can only drop or hold. It is kept across a resume and a race relay, but a full fine-tune's next layer
  window starts from the configured ceiling again. Reset lr at Max lr leaves a locked group alone.

Together they allow "start high, finish low": a start rate and Max lr of 1e-3 with Keel to learn the body fast, then,
once likeness stops improving (a lookahead pull, which needs probes with face references), a lower rate such as 1e-4
held to the end.

</details>

<details><summary>Keel (`keel5`)</summary>

**Keel** (`optimizer: keel5`, 4.159.0) is Automagic 5 built for character LoRAs: the same rate, groups and state, plus
mechanisms aimed at keeping the identity.

| Mechanism | What it does |
| --- | --- |
| *Gauge preconditioner* | scales each LoRA pair's two matrices so that neither takes the whole step |
| *Cautious mask* | drops the elements where that preconditioned step disagrees with the raw gradient |
| *Noise bands* | give the quiet noise levels, where the face forms, steps as large as the loud ones (**Band weights** `identity` favours the middle levels) |
| *Consensus gate* | scales each element by how many of the step's photos agree on its direction (it needs a gradient accumulation of 2 or more) |
| *Probe-gated lookahead* (off by default) | anchors the weights at each probe that sets a new best likeness and, after a few probes without a gain, pulls the weights part of the way back toward the anchor and cuts the rate |
| *Face-token gain* (off by default) | moves the weights that serve the face's tokens more than the background's (it needs face detection) |

- With every switch off it is Automagic 5 to the bit, and a Keel state resumes under Automagic 5 and the other way round.
- **Two mechanisms do less on Automagic 5.** It evens each tensor's gradient out first, so the noise bands only matter
  between the micro-batches of one step. Its rotated step can flip a sign after the cautious mask, so since 4.160.0 the mask
  runs again on that final step and no element steps against its gradient.
- Every Keel setting is a race key. It has trained real LoRAs but has not been raced yet, so the Wizard still recommends
  AdamW 8-bit: race them.
- The first Keel (`keel`, v2.22.0) was the same on Automagic 4; it was removed with Automagic 4 in 4.159.0, and a config
  naming it loads as `keel5`.
- The design, the measurements to run and every option are in the README's *Keel* section and `docs/keel-optimizer.md`.

**Speed, by version:**

- **4.163.0:** Automagic 3 batches its step the same way as 4.162.0, so `keel3` and `automagic3` launch about 6 and 3
  operations per tensor instead of about 55 and 50.
- **4.162.0:** Automagic 5 steps all the tensors of one shape together (a LoRA's factors of each size as one batch), so a
  `keel5` or `automagic5` step on a LoRA launches a few hundred GPU operations in all instead of over a hundred per tensor.
- **4.161.0:** Keel5 runs on Automagic 5's fused Triton kernels (on a CUDA GPU with Triton; its gains and final mask are in
  them), and Automagic 5's other step no longer waits on the GPU twice per weight matrix. A `keel5` step costs less than
  before (still more than `keel3`'s: Automagic 5 does more per weight).

**History gate** (`keel_history`, 4.168.0, `keel5` and `keel5_fb` only, 0 = off, the default) asks the consensus
gate's question over time instead of within the step, so it also works at gradient accumulation 1: a weight that has
kept moving the same way over the last 64 or so photos takes its full step, one that flips from photo to photo a
smaller one (never under 1 minus the value).

It starts after 64 steps, is at full strength from step 128, and costs no memory. It has never been raced, and in two
small synthetic tests it learned a little slower at first, ended level or very slightly worse and did not reduce
memorising (the self-tuned rate rose to make up for the smaller steps), so race 0.5 before relying on it.

</details>

<details><summary>Keel (face + body) (`keel5_fb`)</summary>

**Keel (face + body)** (`optimizer: keel5_fb`, 4.159.0; `keel_fb` since v2.23.0 on Automagic 4) is the same optimizer,
one class, with the body treated as the face's equal. Two mechanisms differ.

The *consensus vote* weighs each photo's gradient by its size (**Consensus vote** `magnitude`; `auto` picks it for
`keel5_fb` and the equal-vote sign count for `keel5`), so a full-body photo outweighs a face close-up on the body's
weights instead of each photo getting one vote on weights it knows nothing about.

The *token gain* adds a *body share* next to the face's (**Body weight**, default 1): the person's tokens outside the
face box, each region's share measured against its own typical value because the body covers far more tokens than the
face, the two combined as a weighted geometric mean, and a step with no body (or no face) moving the gain by the other
alone.

It also brings the **Band weights** preset `subject`, a plateau over the middle noise levels, where the build is
decided, instead of `identity`'s drop at the loud ones. With the default settings the two differ by the vote alone,
since the gain is off in both: set **Face gain** to 0.5 or 1 to bring the body share in.

The body share needs person masks (SAM 3 or MediaPipe), so region maps cached before they were needed give a one-time
note in the log and the face share alone until they are rebuilt. The vote costs 4 bytes per weight during the step
instead of 1.

The probes' combined likeness score that the lookahead and the best checkpoint follow is still weighted toward the
face, so set the probes' face and body weights equal when you race it. Not measured yet: race `keel5` against
`keel5_fb` with gradient accumulation of 2 or more, or the vote has nothing to compare.

</details>

<details><summary>Keel on Automagic 3 (`keel3`, `keel3_fb`)</summary>

**Keel on Automagic 3** (`optimizer: keel3` and `optimizer: keel3_fb`, v3.27.0) puts Keel and Keel (face + body) on
Automagic 3's step and learning-rate controller instead of Automagic 5's. Everything Keel adds works the same way: the
gauge preconditioner, the cautious mask, the noise bands, the consensus gate, the lookahead and the token gain. What
changes comes from Automagic 3:

- The rate follows Automagic 3's extremes-only vote: only a window of signs that all agree votes up, and only a
  perfectly alternating one votes down.
- **Polarity history** and **Clip threshold** apply, as with Automagic 3.

With every Keel switch off, `keel3` is Automagic 3 exactly. A training state resumes between `automagic3`, `keel3`,
`automagic5` and `keel5`. Not raced yet: race `keel3` against `keel5` and `automagic3` before relying on it.

</details>

<details><summary>What real Keel tests have shown so far</summary>

These were run with the first Keel, on Automagic 4, in two races on one small body-only set of generated images,
on Qwen-Image 2.1 at 1 MP with 8 probe seeds, so read them as a good start and not as settled:

| Setting | Tested | Result | Recommendation |
|---|---|---|---|
| Automagic lr groups | one rate against `by_type`, 2000 steps | One rate won, 27.2 to 22.8 on the body score (p = 0.03) | Use one rate |
| Max lr | 1e-3, 5e-4, 3e-4, 1000 steps | A tie: 33.1, 30.2, 32.2, no gap held across seeds | Keep 1e-3, or 3e-4 for the gentlest setting |
| Steps | 1000 and 2000 | Still improving near the end of both | Plan on more than 1000 |
| Body probe | one like the data, one in a new pose and scene | Only the new pose showed the body carrying over | Use a probe unlike your data as well |

Keel against AdamW 8-bit, the face-and-body version, the face gain, the consensus gate, the lookahead and the band
weights have no results yet, so the Wizard still recommends AdamW 8-bit. Leave them at their defaults unless you are
racing them.

When you compare runs, use 8 probe seeds and turn the copy check on. Reference races between Hull and AdamW 8-bit at
0.25 MP showed the same settings and seed scoring 57.2 and 40.0 in different races, and the 57.2 was the only run over
the copy limit, memorising one photo. A gap of up to about 15 points between two single runs can be chance, and a very
high score can be copying.

Repeat a close race with a second seed. Remove any watermark from your images too: one was learned into some probes.
The full tables are in `docs/keel-test-results.md`.

</details>

<details><summary>Hull</summary>

**Hull** (`optimizer: hull`, v2.36.0) is an optimizer written from scratch, planned for body identity: build,
proportions, structure and skin detail, with the face no worse. Its base rule takes evenly sized steps on each layer,
measured as a change in the layer's weights, however the LoRA's two matrices happen to be scaled. In races it about
matches AdamW 8-bit, and nothing shows it beats AdamW. Treat it as an experiment.

*Hull body regions* (`hull_regions`, v2.40.0, off by default) is the first body mechanism. Set to *Body parts*, it
finds skin, hair, clothes and face in each photo and pushes the update harder on body skin and the body's outline, by
*Hull body gain* (`hull_gain_body`, 1.5). **Leave it off unless you are testing it.**

In two races on one fictional character it did not improve the body: it tied on one seed and scored 26.3 against 41.0
on the other, with a lower body and face score. It adds about 9% to a step with torch.compile off and about 2%
compared with compile on, and it needs compile off. It refuses flip augmentation, region-weighted loss and a parallel
race.

A later check found no reason to expect a gain: body gradients agreed no better than face or background ones, though
that was one character, and the check can't tell photos apart from noise.

*Hull step* (`hull_rho`, on the Train tab under Optimization; the wizard does not offer Hull) is the size of a step,
as a change relative to each layer's frozen weight. It has no default, so you have to set one.

Start at 0.0002: in those reference races it matched AdamW 8-bit, while 0.0001 scored clearly lower without copying
less. 0.001 is too high: in a race on another set (December 2026) it broke down after 580 steps, and 0.0002 tied AdamW
again. A resumed run takes the step you set now (since 4.170.1; before, the saved one stayed).

Four more runs of each, on one fictional character, tied too: best smoothed score 33.5 against 33.6, give or take
about 6, with identical runs up to 10 points apart. That shows no gain from Hull, and it does not show the two are
equal. AdamW 8-bit remains the recommendation, and Hull's development is paused.

The learning-rate schedule acts on it, and *Learning rate* and *Max grad norm* are not what sets its step. Hull trains
plain LoRAs only: LoKr, LoHa, GLoRA, OFT, BOFT, the combined kinds, DeLoRA, PSOFT, HRA, DoRA and fine-tuning are
refused.

So is anything that could raise its step or train on a judge: the likeness learning-rate controller, the curriculum, a
*loss watch* multiplier above 1, a FaceNet identity loss, reward fine-tuning and self-training. In a race it needs the
gold face scorer set to AdaFace (or FaceNet) and the copy check on.

A step costs about 100 to 150 ms more than fused AdamW, around 6% of a typical training step.

`docs/hull-optimizer.md` describes the whole plan: the update rule, the body mechanisms, the judges, how it would be
validated on synthetic characters and consenting volunteers, and the order it would be built and raced in, each part
staying only if a race shows it helps.

</details>

### Pull back on held-out photos, and timestep switching

Since 4.118.0, for every Keel optimizer with **Lookahead** on. Both are off by default, and neither has been tried on a real
training run yet.

**Not available:** both in a race; the switches with a full fine-tune, `clean_share`, Wan 2.2 A14B and
MiniMax-H3-Image; the held-out option on LTX, Wan 2.2 A14B and Ostris MGIT.

<details><summary>Use held-out photos</summary>

**Use held-out photos** (`keel_lookahead_holdout`) makes the lookahead follow the held-out photos' subject score
(face, hair and skin together, from the [region sweeps](#region-sweeps-and-held-out-photos)) instead of the likeness
probes. It needs held-out photos: **Hold out N photos** or a held-out percentage above 0.

- **Grace probes** then counts held-out sweeps, not probes.
- The sweeps read a fourth noise level, 0.9, so a sweep takes about a third longer. The held-out best, `holdout_patience`
  and the held-out steering rule read the mean over four levels, and the scores cannot be compared with runs on three.
- If the sweeps stop working, the lookahead goes back to the probes and the log says so. Without probes, pulling back and
  the switches are off for the rest of the run. A resume tries the held-out photos again.

</details>

<details><summary>Switching the timesteps at a pull</summary>

**After 1st pull: timesteps** and **After 2nd pull: timesteps** change the timestep sampling at the first and the second
pull, whichever score the lookahead follows. After the last switch, pulls work as they always did. Example: start on
`style`, whose high noise levels shape the body, then `logit_normal`, then `identity` for detail at a lower rate.

- **1st switch lr** and **2nd switch lr** set the rate at that pull (0 = the normal pull setting). Turn on **Pull lowers
  Max lr** so that the rate cannot climb back.
- After a switch, scores are judged against that type's own start, so a new type is not cut short for starting below the
  earlier best. The weights are still pulled toward the best-scoring ones, by **Pull-back**.
- The early stops (`likeness_patience`, `step_up_stop_patience`, `holdout_patience`) wait for the last type and then count
  from zero. A score still has to beat the whole run's best to start the count again, so give the patience some room.
- A resume from a saved training state goes on in the same type. A new run started from a LoRA file begins at the first.
- The Monitor and the run report show the type in use and the step it started.

**Step limits per type** (since 4.119.0): **1st type: min steps** / **max steps** and **2nd type: min steps** / **max
steps**, all 0 (no limit) by default, counted from the step the type began. The last type has none.

- Before the minimum nothing is pulled. A pull that came due is made at the first check after it that still shows no gain.
- At the maximum the weights are pulled back and the timesteps change, even while the score improves. This also works with no
  probes or held-out photos to follow.
- A maximum holds the early stops until its switch has happened.

**A LoRA at each switch** (since 4.119.0) is saved on its own:
`<job>_switch1_<type that finished>_<step>.safetensors`, then `_switch2_`. It holds the weights after the pull, or the
weight average when that is on. Keep checkpoints and trimming never delete these files, and no likeness score is shown
for them, because the probe of that step scored the weights before the pull.

</details>

## Automagic, Keel and Hull settings by name

Every setting of the self-tuning optimizers and of Hull with its default and limits. Leave them alone unless you are
racing them.

<details><summary>The optimizer choices</summary>

The optimizer choices (`optimizer`) are `adamw` (default), `adamw8bit`, `adafactor`, `came`, `automagic3`,
`automagic5`, `keel5`, `keel5_fb`, `keel3`, `keel3_fb`, `hull`, `muon`, `normuon` and `prodigyplus`. With LoRA
Isolation on, an Automagic or Keel pick trains with AdamW instead (at your rate when it is between 1e-6 and 1e-3, else
2e-4) unless `isolation_keep_optimizer` is on (off by default, untested): DOP's every-other-step pull-back drove
Automagic's rate to its floor.

</details>

<details><summary>Automagic 3, Automagic 5 and Keel (`automagic_*`)</summary>

| Setting | Default | What it does |
| --- | --- | --- |
| `automagic_min_lr`, `automagic_max_lr` | 2e-5, 1e-3 | Floor and ceiling of the self-set rate. |
| `automagic_polarity_history` | 8 | Automagic 3 and Keel 3: the sign-history window (2 to 64). |
| `automagic_clip_threshold` | 1.0 | Automagic 3 and Keel 3: the update's trust region (above 0). |
| `automagic_groups` | `single` | `single` (one rate) or `by_type` (text, attention, feed-forward and other layers each adapt their own). |
| `automagic_depth_rates` | off | Automagic 5 and Keel 5: a rate for the early and middle layers and one for the late ones. Off = one for every layer. On by default before 4.170.0. |
| `automagic_momentum` | 0 | Automagic 5 only: each step follows an average of the last updates (0 = off, below 1; ai-toolkit uses 0.9). |
| `automagic_lr_reset`, `automagic_lr_reset_to` | off, 0 | The saw-tooth reset ([Controlling the self-tuned rate](#controlling-the-self-tuned-rate-4240)). |
| `automagic_taper`, `automagic_taper_to` | 0, 0 | The late taper: the last share of the run over which the rate falls, and the rate it ends on (0 = Min lr). |

</details>

<details><summary>Keel (`keel_*`)</summary>

All of them are race keys.

| Setting | Default | What it does |
| --- | --- | --- |
| `keel_gauge`, `keel_gauge_eps` | on, 0.01 | The gauge preconditioner on each LoRA pair, and its floor. |
| `keel_cautious` | on | Drops elements where the preconditioned step disagrees with the raw gradient. |
| `keel_pair_sigma` | on | One noise level per step for all its micro-batches. |
| `keel_bands` | 8 | Noise bands (1 to 64; 1 = off). |
| `keel_band_weights` | empty | A multiplier per band: empty (all 1), `identity`, `subject`, or one number per band separated by commas. |
| `keel_consensus`, `keel_consensus_power` | 0.5, 2.0 | The cross-photo consensus gate (0 = off, 1 = a hard AND-mask) and its exponent. |
| `keel_consensus_mode` | `auto` | `sign`, `magnitude` or `auto` (sign for `keel5` / `keel3`, magnitude for `keel5_fb` / `keel3_fb`). |
| `keel_history` | 0 | Keel 5: the history gate (0 = off, up to 1), a smaller step for weights whose direction flips from photo to photo. Works at gradient accumulation 1. |
| `keel_lookahead` | off | The probe-gated lookahead. |
| `keel_lookahead_pullback` | 0.5 | How far a pull moves the weights back toward the anchor (above 0, at most 1). |
| `keel_lookahead_lr` | 0.7 | The rate multiplier at each pull (above 0, at most 1). `keel_lookahead_lr_to` (0 = off) sets an absolute rate instead. |
| `keel_lookahead_grace` | 2 | Probes without a gain before a pull. |
| `keel_lookahead_lock` | off | After a pull, Max lr drops to the pulled rate for the rest of the run. |
| `keel_lookahead_holdout` | off | The lookahead follows the held-out photos' subject score instead of the probes (needs `holdout_images` or `holdout_percent`). With Resolution step-up it needs `step_up_holdout` as well. |
| `keel_lookahead_switch1`, `keel_lookahead_switch2` | empty | The timestep sampling to change to at the 1st and the 2nd pull (empty = no switch; the 2nd needs the 1st). |
| `keel_lookahead_switch1_lr`, `keel_lookahead_switch2_lr` | 0 | The rate set at that pull (0 = the normal pull setting; below Max lr). |
| `keel_lookahead_stage1_min`, `keel_lookahead_stage2_min` | 0 | Steps the 1st and the 2nd timestep type run before a pull can happen (0 = no limit) |
| `keel_lookahead_stage1_max`, `keel_lookahead_stage2_max` | 0 | Steps after which that type is switched even while the score improves (0 = no limit; not below the minimum) |
| `keel_face_gain` | 0 | The face-token gain (0 = off; needs face detection). `keel_face_gain_max` (2.0) bounds it to 1 / max to max; `keel_face_gain_beta` (0.9) smooths it. Refused with DeLoRA, PSOFT and on SDXL, LTX, Wan 2.2 A14B and Ostris MGIT. |
| `keel_body_weight` | 1.0 | `keel5_fb` and `keel3_fb`: the body tokens' weight against the face's in the gain (0 = face only). |

</details>

<details><summary>Hull (`hull_*`)</summary>

`hull_rho` is required and above 0; there is no default step.

| Setting | Default | What it does |
| --- | --- | --- |
| `hull_betas` | `[0.9, 0.99]` | Momentum and second moment. |
| `hull_state_dtype` | `fp32` | The momentum's number format; `bf16` is accepted by the check but ignored with a warning. |
| `hull_clip` | 5.0 | Per-channel clip (it replaces `max_grad_norm`). |
| `hull_factor_cap` | 0.2 | The most a step may move a factor, as a share of its balanced size. |
| `hull_safety_cap`, `hull_gain_max` | 0, 2.0 | The step's cap in steps of rho (0 = twice the larger of 1 and `hull_gain_max`) and the largest region gain (at least 1). |
| `hull_regions` | `off` | `off` or `parts`: body gains on skin and the silhouette ring. `hull_gain_body` is 1.5 (between 0.5 and `hull_gain_max`), `hull_gain_background` 1.0 (0.5 to 1), `hull_ring_cells` 1, `hull_face_safe` on, `hull_retreat` 0.5. |
| `hull_ns_iters`, `hull_damping` | 30, 1e-6 | Newton-Schulz iterations per matrix root and the Grams' damping. |

</details>

<details><summary>Per-image loss watch (`loss_watch`)</summary>

**Per-image loss watch** (`loss_watch`, off by default) tracks every picture's noise-normalised loss and gives a
verdict each epoch. `per_image_lr` (off) acts on the verdicts: a stuck picture is throttled to x0.5 then x0.25, an
exhausted one to x0.6 (not with Automagic or Keel).

An epoch counts every resolution and repeat of a picture, up to a dataset's `samples` cap. A picture that did not come
up in it keeps its verdict and its rate. Before, an epoch ended after as many samples as there are pictures, so with
several resolutions or repeats some pictures were judged twice on the same numbers, and throttled or excluded too early.

A run resumed from a training state goes on with every picture's record, so a throttled picture stays throttled. A
picture whose caption changed starts as new, and a state from an older version has no records.

| Threshold | Default | What it does |
| --- | --- | --- |
| `loss_watch_buckets` | 40 | Noise-level buckets the losses are compared in |
| `loss_watch_beta` | 0.9 | Smoothing |
| `loss_watch_high` | 1.3 | A residual above the median times this is hard |
| `loss_watch_fence` | 1.5 | How far out a picture must be to count as stuck (0 = the old rule) |
| `loss_watch_low` | 0.7 | Below it is easy or learned |
| `loss_watch_improve_tol` | 0.03 | The change that counts as improving |
| `loss_watch_healthy_mult` | 1.0 | Fizgig uses 1.1; Hull refuses above 1 |
| `loss_watch_exclude_after` | 0 (never) | Epochs at the lowest throttle before a picture is left out |

</details>

## Regularisation dataset

A second folder of ordinary pictures that keeps the LoRA from changing everything else besides your subject.

Not measured: Fizgig published no numbers for it, and here it has only run in the CPU tests on a tiny model, never
on a real model or a GPU. Treat it as something to try and compare.

<details><summary>How it works and its settings</summary>

New in v3.20.0, after Fizgig's regularisation dataset. For a LoRA that changes too much besides its subject: plain
prompts drift toward the subject, or the model's whole look shifts. You give the run a second folder of ordinary
pictures of the same kind of thing (other people for a person, other dogs for a dog), each with its own caption and
without your trigger word.

They train beside your pictures, so the model's idea of that kind stays in place while the LoRA learns your subject.
Set it in the Train tab's *Regularisation dataset* section.

| Setting | Default | What it does |
| --- | --- | --- |
| `reg_dir` | empty (off) | The folder; its sub-folders count. |
| `reg_weight` | 1.0 | How much one of its pictures counts in the loss against one of yours. Lower makes it a lighter anchor. |
| `reg_per_epoch` | -1 | How many of them an epoch trains on: -1 as many as your own pictures, 0 the whole folder, N that many. Each picture size keeps the whole part of its share and the places left over are drawn again each epoch (since 4.7.0), so a size with less than one picture's share still trains, in proportion. |
| `reg_caption` | empty | Since 4.44.0: the caption for pictures without one (no caption file, or an empty one), e.g. "a woman". Empty keeps the old rule: such a picture stops the run. Do not put your trigger word in it. |

- Use real pictures, not ones the model made. Every picture needs a caption: the run stops at its start and names
  the pictures that have none, unless `reg_caption` gives one caption for all of them.
- Each epoch takes the next pictures of a shuffled pass through the folder, so the whole folder comes up before any
  picture repeats.
- A run is counted in steps. With the default share, half of the steps train regularisation pictures, so raise
  `steps` (about double) to give your subject as many as before. The log says the share at the start.
- Their captions are never dropped, and they get no crops, region weights or identity loss. Face analysis, held-out
  photos, likeness references, the copy check, training maps and the per-image loss watch do not see them.
- Not with LoRA Isolation (pick one of the two) or a full fine-tune. The folder must be apart from your dataset
  folders.
- On vast.ai, a run queued through the Fleet tab sends the folder with the run.

</details>

<details><summary>When ticking another dataset clears it</summary>

- Since 4.61.0, ticking a dataset on the Train tab that replaces the last one (none ticked, and not one of the last
  picks) clears the regularisation folder and its settings, LoRA Isolation and its settings, the subject description of
  the preset prompts (`probe_subject`), and face and body references outside the new folder, with a note saying what was
  cleared.
  - The trigger word stays, because you may have typed the new one first. The note names it, so change it if it is the
    last subject's.
  - Adding a second folder beside a ticked one, ticking the same folder again, Reset, the Wizard, a loaded config, a
    queue entry and the settings restored when the page opens change nothing.
  - Ticking the new folder before unticking the old one counts as adding a subject, so nothing is cleared then.

</details>

## Several datasets and resolutions

Train on several folders or picture sizes at once, each with its own repeats and weight, or step the resolution up as
training goes on.

<details><summary>Buckets, loss weight and the per-epoch cap</summary>

Train at several resolutions at once (the images are bucketed by shape), or step up from low to high resolution as the
likeness plateaus. Each dataset can have its own resolutions and repeats.

Since 3.36.0 each dataset row also has a **Loss weight** (`weight`, above 0; 0.5 trains that dataset's pictures half
as firmly, its LoRA Isolation pairs included) and a **Per epoch** cap (`samples`; 0 = every picture times its repeats,
N = at most N of them per epoch, crops counted, a different draw each epoch).

The cap keeps a large side dataset from crowding out the main one; steps per epoch stay the same, the wizard's step
estimate follows it, and sampling weights act inside the capped share. A resumed run draws a new subset from that
point on.

Buckets keep the pixel count of the selected resolution (like ai-toolkit): 0.25 MP is ~512x512 of area, 4 MP
~2048x2048, whatever the aspect ratio. `min_bucket_side` / `max_bucket_side` only bite on extreme aspect ratios; the
minimum is capped at half the resolution and the maximum raised to twice it. A bucket is never longer than the model has
positions for (4096 px on Anima, 8192 px on Z-Image and FIBO 2.0); only resolutions above 4 MP or a raised
`max_bucket_side` get that far.

</details>

## Memory and speed settings by name

The settings that trade memory for speed, with their defaults and what each needs. [Models and
memory](RulzTrainer-Models-and-memory) explains which to use on which card.

<details><summary>Memory: checkpointing, block swap and offload</summary>

| Setting | Default | What it does |
| --- | --- | --- |
| `gradient_checkpointing` | on | Recomputes activations in the backward pass to save memory. Block swap, activation offload and kept attention outputs all need it. |
| `checkpoint_keep_blocks` | -1 | With checkpointing, blocks that keep their activations instead of recomputing: -1 as many as the free memory allows (measured), 0 none, N the last N. SDXL takes -1 or 0 only. |
| `block_swap`, `block_swap_compile` | 0, off | Frozen blocks wait in RAM and stream to the GPU as they run; with `block_swap_compile` each block's forward is compiled too (experimental). One GPU only; not with a fine-tune; not on SDXL or Wan 2.2 A14B. |
| `activation_offload` | off | Checkpointed blocks' saved inputs wait in pinned RAM until the backward (experimental). |
| `checkpoint_save_attention` | off | Checkpointed blocks keep their attention outputs so the backward skips recomputing attention: same gradients, more memory per block (experimental; 2.5 to 5.8% faster on an RTX 5090 with every block checkpointed, see [Models and memory](RulzTrainer-Models-and-memory)). |
| `ffn_chunk_rows` | 0 | MiniMax H3 models only: each block's feed-forward runs this many tokens at a time (256 to 65536; 2048 is a start), each piece recomputed in the backward, for less VRAM on long clips and large pictures. Same results, one more pass of the feed-forward; not in compiled or block-swapped blocks (4.158.0, experimental, not measured on a GPU). |
| `oom_retries` | 3 | See [Saving](#saving). |
| `text_encoder_device` | `auto` | Where the text encoder runs: `auto` (split across GPUs and CPU), `cuda:0`, `cuda:1` or `cpu`. |

</details>

<details><summary>Several GPUs</summary>

| Setting | Default | What it does |
| --- | --- | --- |
| `multi_gpu`, `devices` | `off`, `cuda:0,cuda:1` | `off`, `data_parallel` (a model copy per GPU, faster) or `model_split` (blocks across GPUs, memory only); the first device is the primary. A fine-tune cannot run data parallel. |
| `split_plan` | empty | A manual block plan for `model_split`, such as `cuda:0=0-25;cuda:1=26-41`; empty balances by itself. |
| `parallel_jobs`, `dp_balance` | on, `auto` | With several GPUs: split samples, probes and caching across them, and give each GPU batches by its measured speed (`off` = lockstep, `auto`, `grow`). |

</details>

<details><summary>Quantization and file formats</summary>

| Setting | Default | What it does |
| --- | --- | --- |
| `transformer_quant`, `text_encoder_quant` | `auto` | `auto`, `none`, `int8`, `int8_convrot` or `nvfp4`: the precision the model and the text encoder run in. Details below. |
| `model_file_quant`, `text_encoder_file_quant` | `int8_convrot` | The format downloaded from Comfy-Org when a model file field is left empty. Details below. |

**`transformer_quant`, `text_encoder_quant`:**

- `auto` keeps the format of a file that is already quantized. An unquantized file is quantized on load to fit the memory of
  the GPUs it is split over (the per-model thresholds are on [Models and memory](RulzTrainer-Models-and-memory)).
- SDXL refuses `nvfp4`; Anima takes `auto` or `none` for the text encoder.

**`model_file_quant`, `text_encoder_file_quant`:** which formats exist depends on the model (`bf16` often, and `fp8_scaled`
for Krea 2 and others). Where there is no `int8_convrot` file the default fetches another:

| Model | Model file | Text encoder file |
| --- | --- | --- |
| FLUX.2 Klein 9B | `fp8_scaled` | `fp8_scaled` |
| FLUX.2 Klein 4B | `bf16` | `bf16` |
| LTX-2.3 | `bf16` | `fp8_scaled` |
| Wan 2.2 A14B | `fp8_scaled` | `int8_convrot` |
| Wan 2.2 TI2V-5B | `bf16` | `int8_convrot` |
| Anima | `bf16` | `bf16` |
| Z-Image | `bf16` (also when you pick `int8_convrot`) | `bf16` |

</details>

<details><summary>int8 and nvfp4 kernels</summary>

| Setting | Default | What it does |
| --- | --- | --- |
| `int8_matmul` | on | int8 layers multiply int8 by int8 (W8A8). |
| `int8_backward` | `int8` | `int8` (the default since 4.33.0) also quantizes the backward; `bf16` is exact. |
| `fused_lora` | off | A plain LoRA on int8 W8A8 layers adds its up projection in the rescale pass and its input gradient in the backward matrix multiply: the same result up to rounding. Nothing for DoRA, LoKr, OFT or other layers. |
| `nvfp4_matmul` | on | nvfp4 layers on RTX 50 cards use FP4 tensor cores (W4A4); off, or on older cards, the weight is expanded to bf16. |
| `nvfp4_backward`, `nvfp4_backward_cache` | `bf16`, off | `fp4` runs the backward on FP4 tensor cores (faster, approximate); the cache keeps each layer's requantized transposed weight on the GPU. Not with a fine-tune or block swap. |
| `nvfp4_stabilizer_rank` | 0 | (4.127.0, experimental) Keeps the strongest part of each nvfp4 layer in bf16, so the base model is closer to the original. Details below. |
| `nvfp4_fused_lora` | off | (4.127.0, experimental, RTX 50 / B200 only) A plain LoRA on nvfp4 layers runs inside the FP4 path. Not measured on a GPU yet. Details below. |

**`nvfp4_stabilizer_rank`:** each layer quantized to nvfp4 as it loads keeps its top-r part in bf16 (from a quick SVD)
and only the rest goes to FP4 (the SVDQuant idea that FourTune builds on).

- 32 is a sensible try; it costs about r x (in + out) x 2 bytes per layer and some extra loading time.
- It applies to the text encoder quantized on load too, and probes use the same base. Not to a file that is already nvfp4.

**`nvfp4_fused_lora`:** as FourTune does, one kernel quantizes the input and computes the LoRA (and stabilizer) down
projections in the same pass, and a custom FP4 matrix multiply adds the up projections at the end.

- Its first call is checked against PyTorch's own FP4 multiply and turned off if they disagree.
- The same result up to rounding; nothing for DoRA, LoKr, OFT or other layers, and unfused on cards without FP4 tensor cores.

</details>

<details><summary>Attention kernel and `torch.compile`</summary>

| Setting | Default | What it does |
| --- | --- | --- |
| `attention_backend` | `auto` | The attention kernel: `auto` (cuDNN on RTX 40 and 50 cards and B200, else PyTorch's pick), `torch`, `cudnn`, `flash`, `efficient` or `math`. |
| `compile_model`, `compile_cache` | `auto`, `auto` | `torch.compile` of the blocks: `true`, `false` or `auto` (runs of 100 steps or more on a GPU with triton). The cache keeps compiled kernels between machines (`auto`, a folder, or `off`). |

</details>

## Model-specific settings (SDXL, Z-Image)

Settings that only one model family reads.

<details><summary>SDXL, Z-Image and Anima</summary>

- **SDXL prediction** (`sdxl_prediction`, default `auto`): what the UNet predicts: `auto` (read from the model's
  scheduler config, or a single file's v-prediction key or metadata, else epsilon), `epsilon` or `v_prediction`. A
  model named v-pred that does not say so gets a warning in the log: set `v_prediction` yourself.
  - **Zero terminal SNR** (`sdxl_zero_terminal_snr`, off) is for models whose schedule ends at zero SNR (a single
    file's own flag turns it on); it needs `v_prediction` and is refused with `epsilon`. Every other model ignores
    both.
  - SDXL trains at 77 caption tokens and, instead of the default `logit_normal`, at its own uniform timesteps.
- **Z-Image variant** (`zimage_variant`, default `auto`): `auto` reads "turbo" from the model's name (a "de-turbo"
  name counts as Base), or choose `base` or `turbo`.
  - It sets the training adapter (Turbo only), the sample defaults and whether the model counts as distilled, so
    samples skip a second turbo LoRA.
  - A full fine-tune of Turbo loses its few-step look, so the log recommends Base for that; since 4.86.0 a Turbo
    fine-tune keeps the training adapter on, as Fizgig does.
  - Z-Image's recipe is `timestep_sampling: reference` (logit-normal, then a static shift of 3): the log warns when
    you pick another mode or change `timestep_shift`.
- **Anima** (4.45.0) refuses a LoRA target on its LLM adapter and an fp8 base file; previews on Anima Turbo need a
  28-block base (a LoRA trained on the 40-block Anima 2.9B renders on 2.9B itself, so leave `sample_model_path` empty
  there).

</details>

## Wan 2.2 TI2V-5B (4.25.0)

Video LoRAs for Wan 2.2's small 5B model, from pictures and short clips. Experimental and not yet run on the real model.

<details><summary>Files, training, samples and memory</summary>

Text-to-video LoRAs for Wan-AI's 5B, 30-block video model (Apache-2.0, not gated). Pick the **Wan 2.2 TI2V-5B** preset
(`wan22_5b`). Experimental: checked on the CPU with tiny models only, **not yet run on the real model or loaded in
ComfyUI**. When you have a config ready, the check run cases `wan22_5b_stills` and `wan22_5b_clips` try it on your
GPU.

- **Files.** Single files from Comfy-Org/Wan_2.2_ComfyUI_Repackaged (`split_files/`): `wan2.2_ti2v_5B_fp16` (10.0 GB),
  the UMT5-XXL text encoder as `umt5_xxl_fp16` (11.4 GB), `umt5_xxl_fp8_e4m3fn_scaled` (6.7 GB) or
  `umt5_xxl_int8_convrot` (5.7 GB), and `wan2.2_vae` (1.4 GB).
  - Or the diffusers folder Wan-AI/Wan2.2-TI2V-5B-Diffusers (`model_source: hf`).
  - The tokenizer is downloaded once when none is local.
  - Other Wan models (2.1, Fun, VACE, Animate, S2V, Camera) are refused by name; the 14B A14B models, text-to-video
    and image-to-video, are their own presets (see [Wan 2.2 A14B](#wan-22-a14b-4270)).
- **Pictures and clips.** Pictures train as one-frame videos. Clips train when *Frames per training clip* is above 1:
  24 frames per second, rounded down to 4k + 1 frames (49 is 2 seconds); sizes are multiples of 32. The VAE is PAN
  2's, so the latent cache is shared with PAN 2.
- **Training.** LoRA on every linear layer of the 30 blocks, as ai-toolkit does. The captions are encoded with up to
  512 tokens. The Wizard's reference timesteps follow ai-toolkit's Wan 2.2 training (unshifted).
- **Suggested starting points** (ai-toolkit's values, not set for you): training resolution 640, samples 832 x 480
  with 49 frames, rank 32 with alpha 32, learning rate 1e-4.
- **Samples** render with flow-match Euler at shift 5.0 (40 steps, CFG 5.0); the sample shift setting is ignored.
  There is no turbo LoRA.
- **ComfyUI.** The LoRA is saved in ComfyUI's format for the Wan 2.2 5B model and the standard *Load LoRA* node. Not
  yet tried there.
- **Memory** numbers in [Models and memory](RulzTrainer-Models-and-memory) are estimates.

</details>

<details><summary>PAN 2 change in the same version (4.25.0)</summary>

Keel's face gain and Hull's region gains counted the picture in latent cells, while each PAN 2 (and Wan) token holds 2
x 2 of them, so they did nothing on PAN 2. They now act on the video stream's layers (a token is a face token when any
of its cells is; its region gain is the mean of its cells' gains) and skip the text stream.

A PAN 2 run with Keel's face gain or Hull's region gains on now trains differently from before 4.25.0. MiniMax H3 may
have the same problem; not checked yet.

</details>

## Wan 2.2 A14B (4.27.0)

Text-to-video and image-to-video LoRAs for Wan 2.2's large A14B models, which have two experts that are trained in
turn. Experimental, and not yet run on the real models.

<details><summary>The two experts, files and training</summary>

Text-to-video and image-to-video LoRAs for Wan-AI's Wan 2.2 A14B (Apache-2.0, not gated). Pick **Wan 2.2 T2V-A14B**
(`wan22_14b`) or **Wan 2.2 I2V-A14B** (`wan22_14b_i2v`). Each is two 14B, 40-block "experts" of the same shape: a
high-noise expert for the early, noisy steps and a low-noise one for the rest, switched at noise level 0.875 (T2V) or
0.9 (I2V).

Experimental: checked on the CPU with tiny models only (the model matches diffusers' Wan transformer, and the I2V
start picture is built exactly as diffusers does), **not yet run on the real models or loaded in ComfyUI**. When you
have a config ready, the check run cases `wan22_14b_stills`, `wan22_14b_clips` and `wan22_14b_i2v_clips` try it on
your GPU.

- **Files.** Single files from Comfy-Org/Wan_2.2_ComfyUI_Repackaged (`split_files/`): the high-noise expert in
  **High-noise expert file** (`transformer_file`) and the low-noise one in **Low-noise expert file**
  (`transformer_file_2`), `wan2.2_{t2v|i2v}_{high|low}_noise_14B_fp8_scaled` (14.3 GB each, default) or `_fp16` (28.6
  GB each).
  - Give both or neither: the expert you do not train still renders its half of every sample.
  - The VAE is the Wan 2.1 VAE (`wan_2.1_vae`, 254 MB), not the one TI2V-5B and PAN 2 share, so its latent cache is
    separate; the text encoder is TI2V-5B's UMT5-XXL.
  - Or the diffusers folders Wan-AI/Wan2.2-T2V-A14B-Diffusers and Wan2.2-I2V-A14B-Diffusers (`model_source: hf`):
    their experts are fp32 on disk, about 57 GB each, and are read shard by shard.
  - Wan 2.1, Fun, VACE, Animate, S2V and Camera files are refused before anything loads.
- **Two experts in one run.** **Experts to train** (`wan_experts`): `both` (default) keeps a LoRA for each expert and
  alternates them every **Switch experts every** (`expert_switch_every`, default 10) optimizer steps, so each expert
  gets about half the run's steps; `high` or `low` trains one alone. Only one expert is on the GPU at a time: on a
  switch the other expert's weights go to system RAM (about 15 GB free RAM needed at int8). The expert that is not
  training stays exactly as it was.
- **Noise levels.** Drawn evenly inside the training expert's range (ai-toolkit's method). `timestep_sampling`, the
  shift and the sigma bounds are ignored; the run's log names any you set.
- **Optimizer.** adamw8bit is ai-toolkit's choice, and the Wizard and the Optimizer recommend it. Keel and Automagic
  can be used too: each expert's weights are their own parameter groups, so Automagic 5's rate pools never mix the two
  experts, and the waiting expert's state stays untouched. Not yet tried on A14B; the effect on likeness is
  unmeasured.
- **Image-to-video.** Each clip's first frame is its start picture; a picture trains with itself as the start picture
  (as ai-toolkit). **Sample start pictures** (`sample_start_images`) sets one per sample prompt; left empty, the first
  frames of the first 3 training clips are used.
- **Clips.** 16 frames per second, 4k + 1 frames (33 is 2 seconds), sizes multiples of 16. Suggested starting points
  (ai-toolkit's example, not set for you): rank 32 with alpha 32, learning rate 1e-4, training resolution 512, samples
  832 x 480 with 33 frames.

</details>

<details><summary>Samples, saved LoRAs and resuming</summary>

- **Samples.** With **Turbo LoRA** on *auto*, samples use the lightx2v/Wan2.2-Lightning LoRA pair (Apache-2.0, 1.23 GB
  per expert; **Turbo LoRA** is the high-noise file, **Low-noise Turbo LoRA** the low-noise one): 4 steps, CFG 1,
  samples only, never merged into your LoRAs. With Turbo LoRA off: 40 steps; T2V shift 12, CFG 4 (high) / 3 (low); I2V
  shift 5, CFG 3.5 / 3.5.
- **Saved LoRAs.** `<name>_high_noise.safetensors` and `<name>_low_noise.safetensors` (for example
  `job_000200_high_noise.safetensors`), in ComfyUI's format: in a Wan 2.2 workflow load each onto its own expert.
  - A one-expert run saves only its own file.
  - The two files of a save are written together and stamped as one pair, and pruning, best saves, resume, **Previous
    Runs**, **Copy to ComfyUI** (both files, **Keep both** numbers the pair as `<name>_2_high_noise` /
    `<name>_2_low_noise`) and Fleet downloads treat a pair as one checkpoint.
  - Not yet tried in ComfyUI.
- **Resume.** A saved state records a fingerprint of each expert's content, so a run moves between this PC and a
  vast.ai instance; another expert file, or another choice of experts, is refused even with `resume_force`.

</details>

<details><summary>Not available for A14B</summary>

Greyed out in the WebUI:

- **Memory and GPUs:** block swap, compile, kept blocks, model split, data parallel, activation offload, remote render,
  background probes.
- **Kinds of run:** races, fine-tune, LoRA Isolation, block audit, self-training, reward steps, text-embedder training, a
  separate sampling model, EMA.
- **Regions and likeness:** region weights / class weights / watch / steering / sweeps, element boost, held-out photos, the
  identity loss and alignment, attention localization, training maps.
- **Optimizers:** Keel's face gain, `keel5_fb` / `keel3_fb` / Hull.

**Test LoRAs**, **Seed soup**, **Post-hoc EMA** and the **Probe noise check** do not take A14B LoRA pairs yet.

**Memory** numbers in [Models and memory](RulzTrainer-Models-and-memory) are estimates.

</details>

## LTX-2.3 and LTX-2.5 (4.26.0)

Video LoRAs with sound for Lightricks' LTX-2.3 and LTX-2.5. Clips with a sound track also train the voice and sound.
Experimental, and not yet run on the real models.

- **Licences.** LTX-2.3 is under the LTX-2 Community License Agreement and LTX-2.5 under the LTX-2.x Community License
  Agreement.
  - Both are free under $10M yearly revenue; a company at $10M or more needs a paid licence from Lightricks.
  - Trained LoRAs are derivatives and fall under the same licence.
  - For 2.5, when you give a LoRA to anyone you must tell them in writing that it is under that licence.
  - Every saved LoRA carries its licence in its metadata.

<details><summary>The model files</summary>

Text-to-video LoRAs with sound for Lightricks' 22B audio-video models: 48 blocks, each with a video stream and an
audio stream. Pick the **LTX-2.3** preset (`ltx2`) or **LTX-2.5** (`ltx25`). Experimental: checked on the CPU with
tiny models only (the port matches diffusers' LTX-2 transformer), **not yet run on the real models or loaded in
ComfyUI**.

When you have a config ready, the check run cases `ltx23_stills` and `ltx23_clips_audio` (or `ltx25_stills` and
`ltx25_clips_audio`) try it on your GPU.

- **LTX-2.3 files.** Single files only. The all-in-one `ltx-2.3-22b-dev` file from Lightricks/LTX-2.3 (46.1 GB bf16)
  or the fp8 one from Lightricks/LTX-2.3-fp8 (29.1 GB) holds the transformer, both VAEs and the vocoder, so `vae_file`
  stays empty.
  - The text encoder is Gemma 3 12B from Comfy-Org/ltx-2: fp8_scaled 13.2 GB (default), bf16 24.4 GB or fp4_mixed 9.4
    GB; the tokenizer is rebuilt from that file.
  - The nvfp4 file and LTX-2.0 are refused.
  - `model_path` and `sample_model_path` take a local file or folder, `Lightricks/LTX-2.3` or `Lightricks/LTX-2.3-fp8`.
    Anything else is an error that names the setting.
- **LTX-2.5 files.** Only the gated diffusers repo Lightricks/LTX-2.5-Diffusers (`model_source: hf`).
  - Accept the licence on Hugging Face and run `hf auth login` before the first download. Choosing LTX-2.5 in the
    WebUI switches to Hugging Face and hides the single-file fields.
  - Only what training needs is downloaded: `transformer_full` (about 38 GB), the connectors, both VAEs, the vocoder,
    the Gemma 4 text encoder (about 24 GB), the tokenizer and the scheduler.
  - The distilled `transformer/`, the split files in Lightricks/LTX-2.5 and single files are refused. Gemma 4 needs
    `transformers` 5.14.1 or later.
  - LTX-2.5 was trained on long, single-paragraph captions that describe picture and sound: write captions and sample
    prompts that way.

</details>

<details><summary>Clips, training, samples and what is turned off</summary>

- **Clips and sound.** Clips run at 24 frames per second with 8k + 1 frames (rounded down; 49 is 2 seconds); sizes are
  multiples of 32.
  - A clip with a sound track trains voice and sound together with the video: the loss is the video loss plus **Audio
    loss weight** (`audio_loss_weight`, default 1.0, in the Dataset / video section) times the sound loss.
  - Pictures, clips without sound, clips in *Spread over the whole video* mode and a weight of 0 train video only, and
    the sound layers are left untouched on those batches. The dataset log says how many clips have sound.
  - A clip whose file holds fewer frames than its header says is refused rather than trained stretched.
- **Training.** 17 LoRA target groups: the video and audio layers, the cross attention between them, and the gates.
  The noise levels follow Lightricks' own trainer. Suggested starting points (Lightricks' trainer defaults, not set
  for you): training resolution 512, samples 768 x 512 with 49 frames, rank 32 with alpha 32, learning rate 1e-4.
- **Samples.** With **Turbo LoRA** on *auto*, samples use Lightricks' distilled LoRA (2.3: 7.6 GB; 2.5: 9.7 GB,
  downloaded once): 8 steps, CFG 1, for samples only, never merged into your LoRA. With Turbo LoRA off: 30 steps, CFG
  3 (sound CFG 7). Clip samples are saved as an MP4 with sound beside the animated WebP, and the **Samples** tab plays
  the MP4.
- **Turned off for LTX.** Region weights, region class weights, element boost, watch, steering and sweeps, held-out
  photos, the identity loss and alignment, attention localization, training maps, Keel's face gain, `keel5_fb` /
  `keel3_fb` / Hull, reward steps and text-embedder training. `max_token_length` is fixed at 1024.
- **ComfyUI.** LoRAs are saved in Lightricks' own LoRA format (`diffusion_model.<name>.lora_A/B`), which ComfyUI's
  LTX-2 workflows load. Not yet tried there.
- **Memory** numbers in [Models and memory](RulzTrainer-Models-and-memory) are estimates.

</details>

## Edit training with FIBO 2.0 (4.22.0)

Teaches FIBO 2.0 an edit from before-and-after picture pairs. Not yet tested on the real model.

<details><summary>Folder layout, pairing and what an edit run refuses</summary>

- **Folder layout.** The training picture is the result after the edit (`dataset/photo.png`). Its control picture,
  the picture before the edit, sits in a subfolder of the dataset with the same relative path and file name
  (`dataset/control/photo.png`, any image type, letter case included). The caption (`dataset/photo.txt`) is the edit
  instruction; a `.json` caption with `edit_instruction` also works.
- **Switching it on.** Set **Control folder (edit pairs)** on the dataset's row on the Train tab (usually `control`;
  config key `control_dir` in the dataset entry). It must be a subfolder of the dataset. Until it is set, pictures in a
  `control` folder train as ordinary pictures: the Dataset tab says so, and so does a warning at start.
- **Pairing.** Each training picture needs exactly one control picture; a missing or doubled one stops the run with the
  file names. The control picture is cropped to the training picture's size, so a pair should share its aspect ratio.
  The Dataset tab shows how many pairs there are and which pictures have none.
- **Conditioning.** The instruction is encoded together with the control picture, as ComfyUI's **TextEncodeFibo2**
  does with one image, and the control picture also goes into the model as a reference. A plain instruction gets the
  trigger word in front; in a `.json` caption the trigger word goes before `edit_instruction`.
- **During the run.** Likeness probes are off. Samples also render the first 3 pairs (`edit_<name>_step<step>_<n>.png`).
- **Not in this version.** Edit runs refuse races, full fine-tune, identity loss, region-weighted loss, region sweeps
  and held-out photos, training maps, LoRA Isolation, video, trigger-word attention localizing, reward steps,
  self-training, resolution step-up, and samples or probes on a second GPU.
  - Remote render, and parallel jobs on data-parallel runs, are switched off with a log line.
  - One control picture per training picture.
- **Using the LoRA.** Load it in diffusers' `BriaFibo2Pipeline` on Fibo-2.0-dev or Edit Turbo and pass the control
  picture as the image to edit. FIBO LoRAs do not load in ComfyUI.
- **Check run.** The `fibo2_edit` case trains on a made-up colorize set; after it, `python -m rulztrainer.checkrun
  edit-check <tag>` checks that the right control picture gives a lower loss than a shuffled one.

</details>

## Character LoRA settings by name

The identity, likeness and race settings with their defaults. How to use them is on [Character
LoRAs](RulzTrainer-Character-LoRAs).

<details><summary>Region-weighted loss, crops and the identity loss</summary>

All off unless noted.

| Setting | Default | What it does |
| --- | --- | --- |
| `region_weights` | off | Weights the loss by region: `face_loss_weight` 3.0, `body_loss_weight` 1.5, `background_loss_weight` 0.3; `face_margin` 0.25 (face box growth), `region_feather_cells` 1 (0 = hard edges), `region_prior_weight` 0 (background pulled toward the base model; a fine-tune refuses it). Needs InsightFace. |
| `background_kept` | `all` | *Reduce the background sent through the model*, with `region_weights`: `half` or `quarter` sends only the person, a ring around it and that share of the rest. 21 to 36% faster steps with a quarter. Details below. |
| `crop_augment` | `none` | `face` or `face+bust` adds close-up crops of each picture as extra items: `crop_face_scale` 2.5, `crop_bust_scale` 5.0 (times the face size), `crop_augment_min_px` 0 (0 = the training size, never upscaled), `crop_skip_face_frac` 0.15 (already a close-up: no face crop), `crop_skip_cover` 0.70, `crop_augment_weight` 1.0, and the captions `crop_face_caption` ("close-up portrait photo of {caption}") and `crop_bust_caption` ("head and shoulders photo of {caption}"). `{trigger}` there is the picture's trigger word: its dataset's own, else the run's. |
| `id_loss_weight` | 0 | The direct identity loss (needs face references; the applied weight is capped at 0.5). `id_loss_sigma_max` 0.35 (only low-noise steps), `id_loss_every` 1, `id_loss_backend` `arcface` or `facenet`, `id_loss_margin_cells` 2, `id_loss_min_face_cells` 4, `id_loss_random_ref` on. |
| `look_warmup` | off | Pictures the Dataset tab's look filter flags start at loss weight `look_warmup_start` (0.4) and rise to 1 over `look_warmup_epochs` (4). |

**`background_kept`** (*Reduce the background sent through the model*). `half` or `quarter` sends only the person, a
2-cell ring around it and that share of the rest of the background through the model each step.

**Models:**

- Krea 2 (4.64.0).
- MOSS-Image, FIBO 2.0 (text-to-image LoRAs), Qwen-Image 2.1, FLUX 3 Klein, FLUX.2 Klein 9B and 4B, Ideogram 4, Z-Image and
  Anima (4.70.0; **Anima not yet run on a GPU**).
- MiniMax-H3-Image and P-H3-Image (4.71.0). Here one token covers 2x2 cells (32 px), so the choice is made per token: a token
  runs when any of its cells is the person or the face box, the ring is 2 tokens (64 px), the share is counted in tokens and
  the loss reads the 4 cells of each kept token.
- Ideogram 4.6 (4.78.0; **not yet run on a GPU**, not with reference pictures).

**Measured** on an RTX PRO 6000 (1 MP, 300 steps, the same pictures), steps faster than with `all`:

| Model | `quarter` |
| --- | --- |
| MOSS-Image | 36% |
| Krea 2 | 35% (`half`: 25%) |
| FLUX.2 Klein 9B and 4B | 34% |
| Z-Image, FIBO 2.0 and Ideogram 4 | 33% |
| FLUX 3 Klein | 32% |
| Qwen-Image 2.1 | 30% |
| MiniMax-H3-Image and P-H3-Image | 21% (their larger tokens and wider ring keep more of the picture) |

- Peak memory stayed the same, and likeness showed no consistent change (one 300-step run per setting: higher with a quarter
  on six models, lower on three, each difference under 1.5 standard errors of the probe seeds' spread).
- The loss is taken over the kept cells, which also shifts weight toward the subject; the log shows the kept weight share.
- Pictures without a person mask train whole; samples and probes always use the whole picture.
- Batch size 1; refused with Isolation, races, data parallel, the identity loss, region watch / steer / class weights,
  element boost and the attention-tap features.
- Windows plans 1 GB more.

</details>

<details><summary>LoRA Isolation (`isolation`)</summary>

| Setting | Default | What it does |
| --- | --- | --- |
| `isolation` | off | Keeps the LoRA's changes to its own subject. |
| `dop_weight`, `dop_every` | 2.0, 2 | The trigger-free pass that holds the LoRA to the model without it. |
| `isolation_pairs`, `isolation_pair_weight` | 16, 2.0 | Side-by-side pictures per person, and their weight. |
| `isolation_balance` | on | Smaller subject datasets repeat so each trains about as often as the largest. |
| `isolation_class`, `isolation_kind` | empty, `auto` | What the subject of a run with one dataset is, where its row does not say (`class`, `kind`). With several datasets only the rows count. The kind is `auto`, `person`, `thing` or `style`. Before 5.29.0 the two boxes did nothing in a run started from the page. |
| `likeness_per_person` | `auto` | `auto` or `off`. |

Not with a full fine-tune, a parallel race, clips or Wan 2.2 A14B.

</details>

<details><summary>Probes and the likeness score</summary>

| Setting | Default | What it does |
| --- | --- | --- |
| `probe_every` | 0 (off) | Steps between probes; needs `face_refs` and/or `body_refs`. |
| `probe_seeds`, `probe_floor_seeds`, `probe_seed` | 1, 4, 1234 | Seeds per probe (scores averaged), seeds of the step-0 baseline (at least), and the first seed. |
| `probe_size`, `probe_steps`, `probe_cfg` | 512, 8, 1.0 | The face probe is square, the body probe 2:3 with the same pixel count. |
| `probe_ema`, `probe_at_start` | 0.5, on | Smoothing of probe scores and a baseline probe at step 0. |
| `probe_face_prompt`, `probe_body_prompt` | empty | The probe prompts (empty = no such probe; a dataset entry can set its own). |
| `face_model` | `buffalo_l` | `buffalo_l` or `antelopev2` (ArcFace R100). |
| `body_score` | `appearance` | `appearance`, `anchored`, `proportions`, `skeleton3d`, `smplx` or `smplx_ratio`. `body_backend` is `mediapipe+sam3` or `mediapipe`. |
| `face_weight`, `body_weight` | 0.7, 0.3 | Weights of the combined score. |
| `face_gold`, `face_gold_select` | `auto`, on | The held-out second face scorer: `auto` (AdaFace when the run trains against ArcFace), `off`, `adaface` or `facenet`. With the select switch on it, not ArcFace, picks the best checkpoint, stops early and ranks a race. |
| `likeness_normalize` | on | Scores face and body on one scale (0 = a stranger, 100 = the references). `face_scale_span` and `body_scale_span` 1.35, `face_scale_curve` and `body_scale_curve` 1.5 (each at least 1; 1 and 1 = linear). |
| `likeness_noise_band` | 1.0 | Points a change must exceed to count. |
| `likeness_track_best` | on | Keeps `<job>_best.safetensors`; `likeness_track_best_face` and `_body` (off) keep a best for each score. `likeness_best_any_rise` (off) lets any rise replace the best. |
| `likeness_patience` | 0 (never) | Stops after this many probes without improvement. |
| `likeness_lr_control` | off | A rate multiplier driven by the probe trend, between `likeness_lr_min` 0.5 and `likeness_lr_max` 2.0 in steps of `likeness_lr_step` 0.1. Hull refuses it. |
| `likeness_curriculum` | off | Face / body picture weighting and noise bias from the score gap, at `likeness_curriculum_strength` 1.0. Hull refuses it. |

</details>

<details><summary>Races</summary>

`race` with `race_configs`, two or more configurations.

| Setting | Default | What it does |
| --- | --- | --- |
| `race_drop_lowest` | on | After each round the lowest configuration leaves. `race_warmup_probes` (0) probe rounds pass before the first leaves. |
| `race_drop_margin` | 7.5 | Since 4.73.0: the lowest leaves only when its smoothed combined score is at least this many points below the round leader's; 0 drops it however small the gap. Two identical configurations drifted up to 7 points apart from training noise alone, so a smaller gap is not evidence. A closer round drops nobody (a close call). |
| `race_drop_confidence`, `race_max_close_rounds` | 0, 3 | Above 0 (0.9, say): an extra check on top of the margin; the lowest also needs a paired test on the shared probe seeds to put it below the leader with that confidence. The seeds move together with training noise, so this test cannot replace the margin. After `race_max_close_rounds` close calls in a row (from either check) the lowest leaves anyway. |
| `race_patience_drop`, `race_patience` | off, 3 | A configuration leaves after this many probes of its own without improvement; `race_patience_rising` (off) keeps one whose smoothed score still rises. |
| `race_drop_drift`, `race_drop_drift_probes` | 0, 2 | See [the prompt check](#probe-prompt-presets-and-the-prompt-check). |
| `race_follow`, `race_pick`, `race_pick_minutes` | off, off, 30 | The relay: nobody is dropped and everyone continues from the round's winner; with the pick on, you choose the winner on the Monitor (0 minutes = wait until you pick). |
| `race_parallel` | off | One configuration per GPU at the same time (data parallel). |

</details>

## Check run: try the untested features on a real model (3.21.0)

Queues a set of short runs, each trying one feature that has only been tested on the CPU, and reports which ones worked.

**The check run itself has not been run on a real model yet.** It was built and tested with made-up job folders on
the CPU, so its first real use also tests the check run: read a failed case's checks before taking its word.

<details><summary>How to run it</summary>

Several features were released after unit tests on the CPU only (the README says so where it describes them). The
check run turns trying them on a real model into one step: it queues a set of short training runs, each switching on
one such feature, and afterwards reads the job folders and writes a pass / fail table.

```bash
python -m rulztrainer.checkrun --list                                # the cases, what each sets, needs and is checked for
python -m rulztrainer.checkrun queue --config my_run.yaml --dry-run  # the plan on your config; nothing is queued
python -m rulztrainer.checkrun queue --config my_run.yaml            # add the runs to the WebUI's queue
python -m rulztrainer.checkrun report                                # the table of the newest check run
```

- **It starts nothing itself.** `queue` adds the runs to the WebUI's own training queue (Monitor tab), and the WebUI
  starts them one after another, so keep it open. Each run is 30 steps by default (`--steps`); a few cases set their
  own count (`block_swap_compile` 40, the relay race 20, `fibo2_edit` 200).
- **The base config** (`--config`) is a config that already trains on that machine: its model, dataset and output
  folder (a `config.yaml` from a job folder works). Every run is that config made short and plain, plus the settings
  of its one case. The dry run lists every setting it changes.

</details>

<details><summary>The cases</summary>

| Group | Cases |
| --- | --- |
| Base | a plain baseline |
| Data | the regularisation dataset |
| Memory | block swap at the Wizard's count for a rank-64 LoRA and for a LoKr, `block_swap_compile`, activation offloading, keeping attention outputs (`checkpoint_save_attention`), out-of-memory recovery |
| Optimizer | the `normuon` optimizer, `oft_scaled_lr` |
| Adapters | `boft`, `psoft`, `hra` and the combined kinds `oftlora`, `oftlokr`, `loralokr` and `oftloralokr` |
| Likeness and races | `face_model: antelopev2`, `body_score: smplx_ratio`, a relay race with `race_pick` |
| Image models | the *H3 Image likeness* recipe, a Z-Image Turbo LoRA, Anima Turbo previews, the FIBO 2.0 edit run |
| Video models | the Wan 2.2 (TI2V-5B and A14B), LTX-2.3 and LTX-2.5 runs |
| MiniMax H3 | clips with sound (`h3_clips_audio`), recordings (`h3_recordings`), feed-forward chunks (`h3_ffn_chunk_rows`, also on P-H3-Image and MiniMax-H3-Image) and audio preservation (`h3_audio_preservation`) |
| Report | the run report |

A case whose needs are not met (a folder, face or body references, a model family) is left out and the plan says why.

</details>

<details><summary>What counts as a pass, the table and vast.ai</summary>

- **What counts as a pass** is read from the files the run leaves in its job folder: it finished at its last step
  without an error, the loss is a finite number, the final LoRA and sample exist, and the feature left the log line,
  status field or file it writes. The two block swap cases also hold the peak VRAM against the card size the plan was
  made for (`--vram`).
- **The table** has each run's verdict (pass, fail, not exercised, not finished, not started, skipped), last step,
  average loss, peak VRAM and seconds per step, and is saved as `report.md` and `report.json`.
- **On vast.ai:** `queue --fleet --vram 24` adds the runs to the fleet's queue instead (see
  [Cloud and remote](RulzTrainer-Cloud-and-remote)), or run `queue` and `report` on the instance itself.

It does not judge quality (30 steps show that a feature runs, not that it helps), and it rents, stops and pays for
nothing. The README's *Check run* section has every case's needs and the limits of the block swap comparison.

</details>
