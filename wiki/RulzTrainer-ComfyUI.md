# ComfyUI

## Using your LoRA

Copy the trained `.safetensors` file into `ComfyUI/models/loras/` and add a standard **Load LoRA** node after *Load
Diffusion Model*. The Trainer can do the copy for you (see the second box).

- **No plugin is needed** for MOSS-Image, Krea 2, Qwen-Image 2.1, FLUX 3 Klein, FLUX.2 Klein 9B, Ideogram 4, MiniMax H3,
  P-H3-Image and MiniMax-H3-Image: current ComfyUI builds support them.
- **FIBO 2.0 and PAN 2 are the exceptions**: FIBO 2.0 LoRAs load in diffusers, not ComfyUI, and PAN 2 needs a ComfyUI
  build that knows the model.
- **Ostris MGIT** and the **combined adapters** (OFT + LoRA and the like) need extra nodes. Both are in the boxes below.
- **LoRA Isolation**: prompt with the joined trigger (`gweltman`, not `gwelt, a man`).

<details><summary>Models made for ComfyUI but not tried there yet, LoKr files, fine-tunes</summary>

- Z-Image, FLUX.2 Klein 4B, Anima, SDXL, Wan 2.2 and LTX-2.3 / LTX-2.5 LoRAs are made for ComfyUI too (see the box of
  each kind of model). The Wan 2.2 and LTX ones have not been tried in ComfyUI yet, see the
  [README](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/RulzTrainer/README.md#readme) for each.
- LoKr files (`lokr_w1` / `lokr_w2`) load too. diffusers has no LoKr loader, so a FIBO 2.0 LoKr loads only back into RulZ
  AI Trainer.
- A fine-tune's extracted LoRA is a normal LoRA at the rank you chose.

</details>

<details><summary>Copy to ComfyUI: let the Trainer copy the file</summary>

**Copy to ComfyUI** (since v4.14.0, in Monitor > Log & files and Previous Runs > Saved files) does the copy for you.

- It puts the picked LoRA in your ComfyUI `models/loras` folder, in a subfolder per model family unless you switch that
  off.
- The gear button beside it sets the folder. **Detect** finds it through the RulZ ComfyUI Launcher (a ComfyUI in WSL is
  reached as `\\wsl.localhost\<distro>\...`).
- A file of the same name and content is reported as already there; a different one asks whether to replace it or keep
  both.
- The copy is written under a temporary name and renamed when it is complete, so ComfyUI never reads half a file.
- For FIBO 2.0 and PAN 2 the copy also shows a note that the file needs diffusers (FIBO 2.0) or a ComfyUI build with PAN 2
  support.

</details>

<details><summary>The info card beside each copy (since 5.16.0)</summary>

The trainer also writes two files beside the copy, so the ComfyUI folder itself says how to use the LoRA:

- `<name>.rulz.json`: trigger word, strength, steps, CFG, any turbo or companion LoRA. It holds no folder paths, prompts
  or scores.
- `<name>.preview.png`: one picture of what the LoRA was trained to make. It is a picture of your subject: if the ComfyUI
  folder is shared or synced, the picture goes with it.

The strength is the one you picked in **Test LoRAs**, remembered when you download or copy the picked file; without a pick
the card says 1.0, not tested.

- It is on by default: untick **Write an info card beside each copy** where you set the ComfyUI folder.
- Only files the trainer wrote are overwritten, and a card that cannot be written never stops the copy.
- Not tried with a real ComfyUI or LoRA manager yet.

</details>

<details><summary>Image models: which checkpoint, steps and CFG</summary>

- **Krea 2**: train on Raw, use on Turbo (8 steps, no guidance) or on Raw.
  - Since 3.18.0 the file carries alpha / rank in its weights (as for Qwen-Image 2.1), so any alpha loads at the
    trained strength.
  - A file from an earlier version whose alpha differs from its rank loads in ComfyUI at rank / alpha times that
    strength (set the LoRA strength to alpha / rank to make up for it).
- **Qwen-Image 2.1**: use on the base model (25 steps, CFG 1) or Turbo / the Turbo LoRA (8 steps, CFG 1).
  - The file uses diffusers names; ComfyUI maps the feed-forward's gate and up halves onto its fused layer.
  - The training adapter is not in your file and is not needed to use the LoRA.
  - Alpha / rank is in the weights since 3.18.0, as for Krea 2 above.
- **FLUX 3 Klein**: use on Base (50 steps, CFG 3.5) or on the distilled Klein (16 steps, CFG 1). The file uses BFL's
  own names with alpha folded in, which ComfyUI and diffusers both read.
- **FLUX.2 Klein 9B**: use on Base (20 steps, CFG 3.5, are BFL's own settings; the Trainer previews at 40 steps, CFG
  4.5) or on the distilled Klein (4 steps, CFG 1). The file uses BFL's own names with alpha folded in, as ai-toolkit
  writes them. Loading one in ComfyUI has not been tried yet.
- **FLUX.2 Klein 4B**: written like the 9B (BFL's names with alpha folded in). Loading one in ComfyUI has not been
  tried yet.
- **Ideogram 4**: use *LoraLoaderModelOnly* on the conditional model (`ideogram4_*`).
  - Community trainers also apply it to the unconditional model (`ideogram4_unconditional_*`) at a lower strength
    (main 1.0, unconditional about 0.2-0.5), and judge checkpoints this way rather than by training previews.
  - The Trainer's previews have no unconditional model. Since 5.30.0 a
    [Guidance LoRA](RulzTrainer-Training-options) brings them closer to one (on for new Ideogram 4 setups since 5.31.0).
  - The file keeps the checkpoint's names (fused `attention.qkv`), as ai-toolkit's Ideogram LoRAs do.
- **Ideogram 4.6**: the same file layout as Ideogram 4, on the 4.6 model (`ideogram_4.6_*`); it has no unconditional
  model. ComfyUI needs Ideogram 4.6 support.
- **Z-Image**: a standard Load LoRA. The file uses `diffusion_model.layers.N.attention.to_q.lora_A.weight` names with
  alpha, the layout ComfyUI's Z-Image loader maps. Loading one in ComfyUI has not been tried yet.
- **Anima**: a standard Load LoRA.
  - The file is in kohya's layout (`lora_unet_blocks_N_...` with `.lora_down.weight`, `.lora_up.weight` and `.alpha`),
    which ComfyUI maps onto the model's blocks.
  - Train on Base; preview or use it on Anima Turbo (10 steps, CFG 1).
  - The 2.9B model's LoRAs need the 2.9B model, not the 28-block one.
  - Not tried in ComfyUI yet.
- **SDXL**: a standard Load LoRA after *Load Checkpoint*.
  - The file uses the kohya layout with diffusers module names (`lora_unet_down_blocks_1_..._attn1_to_q` with
    `.alpha`), which ComfyUI maps for SDXL.
  - Loading one in ComfyUI or A1111/Forge has not been tried yet.

</details>

<details><summary>MiniMax H3, PAN 2, Wan 2.2 and LTX</summary>

- **MiniMax H3**: a standard Load LoRA on the FL2VA model; the file uses the `lora_A` / `lora_B` layout (alpha = rank)
  that ComfyUI, musubi-tuner and diffusers read. It was trained on stills; how well it carries into motion is not
  known yet.
- **P-H3-Image**: a standard Load LoRA on PrunaAI's P-H3-Image files, at 8 steps, CFG 1. The file uses H3's `lora_A` /
  `lora_B` layout (alpha = rank). Loading one in ComfyUI has not been tried yet.
- **MiniMax-H3-Image**: a standard Load LoRA on Comfy-Org's MiniMax-H3-Image files, at 6 steps, CFG 1, at 4 megapixels
  or more (the model is made for 4 to 20).
  - The file uses H3's `lora_A` / `lora_B` layout (alpha = rank). Loading one in ComfyUI has not been tried yet.
  - Fizgig reports that ComfyUI's default loading (dynamic VRAM) applies a LoRA about 15% weaker on this model, so the
    same seed looks cleaner and a little less like the subject than in the trainer's samples
    ([ComfyUI issue 17690](https://github.com/Comfy-Org/ComfyUI/issues/17690)).
  - Starting ComfyUI with `--disable-dynamic-vram` applies it in full.
  - The int8 file also asks ComfyUI for INT8 attention, so the trainer's own samples differ a little from ComfyUI's
    renders of the same seed.
  - The opt-in `sample_int8_attention` setting makes samples, probes and LoRA tests use the same attention (it needs
    the `comfy-kitchen` package: vast.ai rentals and the Linux installer have it since 4.91.0; on Windows
    `pip install comfy-kitchen`).
- **PAN 2**: stock ComfyUI does not know this model.
  - Use a build with PAN 2 support, such as [speedyrulz/ComfyUI](https://github.com/speedyrulz/ComfyUI), with the
    single files `scripts/pan2/convert_pan2.py` makes, and a standard Load LoRA (model only) after *Load Diffusion
    Model*.
  - Tried with a trained file: the console reports "524 patches attached" for the default targets and the LoRA changes
    single frames and a 49-frame clip; the scene and the motion kept following the prompt, and the likeness was
    clearer in single frames than in a small 480 x 704 clip.
  - Write the prompt in PAN 2's structured JSON format (ComfyUI does not wrap a plain one, and a plain prompt gives an
    unreadable picture) and put your trigger word in `init_frame_visual_description`, in the event descriptions and as
    the subject's `display_name`.
  - 50 steps, CFG 2.5, with the model's default negative prompt.
- **Wan 2.2 TI2V-5B**: a standard Load LoRA on ComfyUI's Wan 2.2 5B model. Not tried in ComfyUI yet.
- **Wan 2.2 T2V-A14B / I2V-A14B**: each checkpoint is two files, `<name>_high_noise.safetensors` and
  `<name>_low_noise.safetensors` (a run that trains one expert saves only its file).
  - In ComfyUI's Wan 2.2 workflows load the `_high_noise` one on the high-noise model and the `_low_noise` one on the
    low-noise model.
  - Not tried in ComfyUI yet.
- **LTX-2.3 / LTX-2.5**: saved in Lightricks' format (`diffusion_model.<name>.lora_A/B`) for ComfyUI's LTX-2
  workflows. Not tried in ComfyUI yet.

</details>

<details><summary>FIBO 2.0 (diffusers) and Ostris MGIT (extra nodes)</summary>

- **FIBO 2.0**: train on dev, use on Edit Turbo (about 4 steps) in diffusers, not ComfyUI.
  - ComfyUI runs FIBO 2.0 itself, in its own fused layout, but RulZ AI Trainer saves FIBO LoRAs in the diffusers
    layout with Bria's module names, and ComfyUI's LoRA loader has no map from those names to its layers, so the file
    is not expected to load there (not tried).
  - The README's
    [FIBO 2.0 section](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/RulzTrainer/README.md#fibo-20-bria-training-on-dev-using-the-lora-on-edit-turbo)
    shows how to load it in diffusers.
- **Ostris MGIT**: install Ostris' nodes, [ComfyUI-Ostris-MGIT](https://github.com/ostris/ComfyUI-Ostris-MGIT), and
  put `ostris_mgit_preview.safetensors` in `models/checkpoints`.
  - Use *MGIT Checkpoint Loader*, then *LoraLoaderModelOnly* with your file, then *MGIT Sampler* (30 steps, CFG 3.5,
    temperature 1.0 to 0.2 as the Trainer's previews).
  - Tried with LoRAs trained in bf16 and int8.
  - A LoRA belongs to the version of the preview it was trained on.

</details>

<details><summary>OFT + LoRA and the other combined adapters: the loader node</summary>

- **OFT + LoRA** (`network_type: oftlora`): use the **RulZ OFT + LoRA + LoKr Loader** node (called RulZ OFT + LoRA
  Loader in 1.17.0) from [ComfyUI-RulZnodes](https://github.com/speedyrulz/ComfyUI-RulZnodes) 1.17.0 or later (install
  it with ComfyUI-Manager), not Load LoRA.
  - The file holds an OFT half and a LoRA half under the key prefixes `rz_oft.` and `rz_lora.`; ComfyUI's own loaders
    keep only one adapter per layer, so they load nothing from it and log "lora key not loaded" for every key.
  - The node applies the OFT half first and the LoRA half second, with a strength for each (`strength_oft`,
    `strength_lora`; 1.0 and 1.0 match the trainer's samples).
  - Put it straight after *Load Diffusion Model*, before any other LoRA, because the OFT half rotates whatever was
    patched before it.
  - Checked on CPU against ComfyUI's own code: a trained file loads to within about 5e-7 of the trainer's result. Not
    tried on a real model yet.
- **OFT + LoKr, LoRA + LoKr and OFT + LoRA + LoKr** (`network_type: oftlokr`, `loralokr`, `oftloralokr`, since
  4.69.0): the same **RulZ OFT + LoRA + LoKr Loader** node, but from ComfyUI-RulZnodes **1.18.0 or later**.
  - These files use the key prefixes `rz2_oft.`, `rz2_lora.` and `rz2_lokr.`; the 1.17.0 node refuses them with a
    message instead of loading part of one, and ComfyUI's own loaders load nothing from them.
  - The node applies the parts in the order OFT, LoRA, LoKr, with a strength for each (`strength_oft`,
    `strength_lora`, `strength_lokr`; 1.0 for each matches the trainer's samples, and a strength for a part the file
    does not have is ignored).
  - With an OFT part, put the node straight after *Load Diffusion Model*, before any other LoRA.
  - The node refuses a file it cannot read whole: an unknown key prefix or tensor name (a newer trainer), parts that
    cover different layers, or parts that patch different layers of the model.
  - Checked on CPU against ComfyUI's own code: files of all four kinds load to within about 5e-7 of the trainer's
    result. Not tried on a real model yet.

</details>

## Likeness scoring nodes

A ComfyUI node pack that scores any pictures for likeness the same way the trainer's probes do.

The repo ships a ComfyUI node pack, `comfyui/rulztrainer_likeness`, that runs the trainer's own face and body scoring on
**any images**, so you can score a finished LoRA's outputs the same way the probes did.

**Install:** link the folder into ComfyUI's `custom_nodes` and restart ComfyUI.

```bash
ln -s /path/to/RulzTrainer/comfyui/rulztrainer_likeness ~/ComfyUI/custom_nodes/rulztrainer_likeness
```

On Windows: `mklink /J <ComfyUI>\custom_nodes\rulztrainer_likeness <RulzTrainer>\comfyui\rulztrainer_likeness`. The
nodes find the RulZ AI Trainer checkout through the link; a copied folder instead needs the checkout's path in
`repo_path.txt` next to `__init__.py`, or in the `RULZTRAINER_DIR` environment variable.

ComfyUI's Python needs `insightface`, `onnxruntime`, `mediapipe`, `transformers` and `openpyxl`; `mediapipe` 1.1 or
newer is recommended.

Then load `workflows/RulzTrainer Likeness Scoring.json` from that folder.

**Three nodes:**

| Node | What it does |
|---|---|
| **Likeness References** | The person to score against: shared references, or separate face and body references; files, folders or connected images. |
| **Likeness Score** | Scores one image, a batch or folders. Gives overall, face, gold face and body averages and every image's own scores, on the normalized scale. |
| **Likeness Export** | A toggle that writes an .xlsx (Summary, Images and References sheets) or CSV files to ComfyUI's output folder (under `likeness/` by default). |

<details><summary>The choices on the nodes, and the scale</summary>

**On Likeness References:**

- *gold_face* also loads the held-out gold face recognizer: AdaFace (the default since 3.14.0) or FaceNet.
- *face_model* (since 3.19.0) picks the face score's model as the trainer's `face_model` does: ArcFace R50 (`buffalo_l`)
  or R100 (`antelopev2`).
- *body_score* is `appearance` (the default) or `proportions`; the trainer's other body scores are not in the nodes.

**On Likeness Score:** since 3.19.0 a face is left unscored, as in the trainer's probes, when a second face is at least
60% the size of the largest or the largest is under 48 pixels.

**The scale** is the trainer's, including the stretched, curved face scale (see
[Character LoRAs](RulzTrainer-Character-LoRAs)).

- Optional base-model images set the 0 of the scale, like the step-0 probe does, and a trainer job folder gives that
  run's exact scale.
- Paths are as the ComfyUI process sees them (a ComfyUI in WSL reads `C:\ai` as `/mnt/c/ai`).

</details>

<details><summary>Gold face: a second opinion on the face score</summary>

The trainer's probes can score each face a second time with AdaFace (FaceNet before 3.14.0), which nothing ever trains
on (`face_gold`).

A run that trains against ArcFace (the reward stage, the identity loss, identity alignment) can raise the ArcFace face
score without the person looking more alike; the gold face shows when that happens.

The nodes score it too, on its own scale shaped like the face's (the weights download into the checkout's `models/`
the first time).

- When you load a trainer run's scale, pick the same recognizer the run used: a FaceNet run's gold scale is not
  applied to AdaFace scores.
- *overall_face* on the Score node picks the face in the overall score: **gold** as the trainer does when its gold
  scorer is on, **arcface** as a run without it, or **auto**, which follows the trainer job folder when you give one
  and uses ArcFace otherwise.
- The overall with ArcFace's face is always in the details and the spreadsheet.

</details>
