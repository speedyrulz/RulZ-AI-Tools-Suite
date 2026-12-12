---
id: minimax-h3
title: MiniMax H3
group: Models
families:
- minimax-h3
settings:
- learning_rate
- sample_start_images
- sample_end_images
- sample_reference_images
- sample_frames
replaces:
- MiniMax H3
dropped:
- item: Setting keys reward_lr, training_maps_images and experiment that the pack attached
  reason: they matched unrelated words
summary: Train image LoRAs on MiniMax H3 (33B video + audio) as one-frame videos. Needs two 16 GB cards in model split or block swap. Experimental. Licence needed in some regions.
---
MiniMax H3 is a 33B video + audio model. Pick **MiniMax-H3-FL2VA**: your pictures train as one-frame videos (one video latent frame and a silent audio placeholder, the loss on the video alone), as musubi-tuner's one-frame mode does. A character or style LoRA trained on stills then loads into H3 video generation (ComfyUI, diffusers, musubi-tuner).

This is experimental: how well a stills LoRA carries into motion is not known yet. For the image-only variants see [P-H3-Image](topic:p-h3-image) and [MiniMax-H3-Image](topic:minimax-h3-image).

## Files and memory

The single files come from Comfy-Org/MiniMax-H3. Pick:

- *pruned int8 ConvRot* (21.0 GB; the full int8 file is 34.0 GB and is pruned on load anyway)
- the Qwen3-VL-32B text encoder cut to 50 layers (int8 27.1 GB or NVFP4 15.7 GB, used for caching and then unloaded)
- the video VAE (5.2 GB)

The 0.6 GB audio VAE is fetched by itself for the silence placeholder.

Nothing fits one 16 GB card whole. Estimates, not measured:

- two 16 GB cards in **model split** (about 10.5 GB of weights each), or
- one card with **block swap** (about 25 of the 50 blocks in pinned system RAM; 64 GB of RAM advised)

The text encoder spreads over the GPUs and system RAM (*Text encoder device* auto). See [Block swap](topic:block-swap) and [Multi-GPU](topic:multi-gpu).

## Training adapter and recipe

H3 is CFG-distilled, so the **training adapter** is on by default: ostris' v3 adapter for the base you train (FL2VA or Ref2VA; circlestone-labs' image adapter before 3.15.0). It is on while your LoRA trains, off for samples and probes, and never saved into the file. musubi-tuner saw one-frame LoRAs break up within about 50 steps without an adapter.

The setup wizard suggests the recipe musubi-tuner and DiffSynth-Studio use:

- rank 16 (32 for styles), alpha = rank
- learning rate ([learning_rate](setting:learning_rate)) 1e-4
- adamw8bit
- H3's own timesteps (*reference*: one base time, shift 12 for video)
- 1 MP buckets on a 32 px grid
- EMA

Samples render on the plain model with lightx2v's 8-step turbo LoRA (CFG 1), or 30 steps without it.

## Clip samples with start and end pictures

Clip samples (*Frames per sample* ([sample_frames](setting:sample_frames)) above 1) on the FL2VA base can start on a picture: **Sample start pictures** ([sample_start_images](setting:sample_start_images), one path per sample prompt). Optionally they end on one: **Sample end pictures** ([sample_end_images](setting:sample_end_images)).

- The pictures condition the clip as first / last frame rows (the FL2VA checkpoint's own mechanism).
- The prompt is read as text only, without the pictures (ComfyUI's *Image to Video* node also shows them to the text encoder).
- Samples only; off when empty. Not yet run on the real weights.

## Clip samples from reference pictures

Clip samples on the Ref2VA base can be made from reference pictures: **Sample reference pictures** ([sample_reference_images](setting:sample_reference_images)).

- One line per sample prompt, up to 2 paths separated by `;`.
- Name them in the prompt as `<Picture 1>` / `<Picture 2>`.
- Each picture is read by the text encoder's vision tower (loaded at the start for this, then freed) and packed as reference rows, as ComfyUI's *MiniMax H3 Reference to Video* node does.
- Samples only; off when empty. Not yet run on the real weights.

## Using the LoRA

LoRAs are saved as `diffusion_model.blocks.N.attn.qkv_proj.lora_A/B` without alpha (alpha = rank), the layout ai-toolkit and diffusion-pipe write. ComfyUI's Load LoRA, musubi-tuner and diffusers read it:

```python
from diffusers import ModularPipeline
pipe = ModularPipeline.from_pretrained("MiniMaxAI/MiniMax-H3")
pipe.load_components(dtype=torch.bfloat16)
pipe.load_lora_weights("output/<job>/<job>.safetensors")
```

## Licence

MiniMax H3 Community License Agreement: users in the USA, EU, UK and South Korea must apply to MiniMax for a license first (platform.minimax.io/h3-license).
