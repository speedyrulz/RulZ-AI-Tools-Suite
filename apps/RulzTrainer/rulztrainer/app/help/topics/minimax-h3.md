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
- train_frames
- train_video_mode
- audio_loss_weight
- audio_preservation_weight
- audio_preservation_every
- ffn_chunk_rows
replaces:
- MiniMax H3
dropped:
- item: Setting keys reward_lr, training_maps_images and experiment that the pack attached
  reason: they matched unrelated words
summary: Train image LoRAs on MiniMax H3 (33B video + audio) as one-frame videos. Needs two 16 GB cards in model split or block swap. Can learn voices from clips with sound and from sound recordings (experimental, not tested on the real weights). Experimental. Licence needed in some regions.
---
MiniMax H3 is a 33B video + audio model. Pick **MiniMax-H3-FL2VA**: your pictures train as one-frame videos (one video latent frame and a silent audio placeholder, the loss on the video alone), as musubi-tuner's one-frame mode does. Clips with sound and sound recordings can also train a voice: see Voices and sound below. A character or style LoRA trained on stills then loads into H3 video generation (ComfyUI, diffusers, musubi-tuner).

This is experimental: how well a stills LoRA carries into motion is not known yet. For the image-only variants see [P-H3-Image](topic:p-h3-image) and [MiniMax-H3-Image](topic:minimax-h3-image).

## Files and memory

The single files come from Comfy-Org/MiniMax-H3. Pick:

- *pruned int8 ConvRot* (21.0 GB; the full int8 file is 34.0 GB and is pruned on load anyway)
- the Qwen3-VL-32B text encoder cut to 50 layers (int8 27.1 GB or NVFP4 15.7 GB, used for caching and then unloaded)
- the video VAE (5.2 GB)

The 0.6 GB audio VAE is fetched by itself: for the silence placeholder, and to read the sound of clips and recordings.

FastVideo's few-step **FastH3** models with video sparse attention (8-Step V2, Trim, Omni, the VSA 4-step preview) are refused, as the model and as the sampling model. Every block has an extra layer, which this trainer does not run. Train on MiniMax H3 itself and load the LoRA on FastH3 in ComfyUI: FastH3 8-Step V2 has H3's layer names and sizes. How well a LoRA carries over is not measured. The dense 4-step preview has H3's own layers and is not recognized; training on it was not tried.

Nothing fits one 16 GB card whole. Estimates, not measured:

- two 16 GB cards in **model split** (about 10.5 GB of weights each), or
- one card with **block swap** (about 25 of the 50 blocks in pinned system RAM; 64 GB of RAM advised)

The text encoder spreads over the GPUs and system RAM (*Text encoder device* auto). See [Block swap](topic:block-swap) and [Multi-GPU](topic:multi-gpu).

Since 4.158.0 block swap takes about 4% more page-locked RAM than the swapped weights, not 57% more: an int8 H3 block's four layers each pinned on their own were rounded up to 604 MB for 385 MB of weights. The log line reports both.

**Feed-forward chunk tokens** ([ffn_chunk_rows](setting:ffn_chunk_rows), experimental, 0 = off) runs each block's feed-forward that many tokens at a time (2048 is a start) and recomputes each piece in the backward, for less VRAM on long clips and large pictures at the cost of one more pass of the feed-forward. Not in compiled or block-swapped blocks. Not measured on a GPU. It works on P-H3-Image and MiniMax-H3-Image too.

## Training adapter and recipe

H3 is CFG-distilled, so the **training adapter** is on by default: ostris' v3 adapter for the base you train (FL2VA or Ref2VA; circlestone-labs' image adapter before 3.15.0). It is on while your LoRA trains, off for samples and probes, and never saved into the file. musubi-tuner saw one-frame LoRAs break up within about 50 steps without an adapter.

The setup wizard suggests the recipe musubi-tuner and DiffSynth-Studio use:

- rank 16 (32 for styles), alpha = rank
- learning rate ([learning_rate](setting:learning_rate)) 1e-4
- adamw8bit
- H3's own timesteps (*reference*: one base time, shift 12 for video)
- 1 MP buckets on a 32 px grid
- EMA

A new setup (the Fizgig [preview recipe](setting:preview_recipe)) renders samples and probes with larryvrh's MiniMax-H3 Turbo LoRA at strength 0.75, 6 steps at CFG 1 (probes at 768 px), or 20 steps without it. A setup saved before 5.32 keeps lightx2v's 8-step turbo LoRA (30 steps without it). Probe scores of the two are not comparable.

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

## Voices and sound

This is experimental and has not been tested on the real weights. Nothing here is a result yet.

H3 makes sound with its video, so a LoRA can learn a voice. Two kinds of file teach it:

- **Video clips with sound.** Set [Frames per training clip](setting:train_frames) above 1. A clip in *Real time from the start* ([Clip frames](setting:train_video_mode)) trains with its own sound. *Spread* clips, clips with no sound track and pictures train no sound.
- **Sound recordings.** Plain audio files need no video: `.wav`, `.mp3`, `.flac`, `.m4a`, `.aac`, `.ogg` or `.opus`. Frames per training clip can stay at 1.

Train only your own voice or a voice you have permission to use.

### Preparing recordings

- One spoken line per file.
- Put a `.txt` of the same name beside it. It holds the exact words that are said.
- A file can be up to 15.083 s (362 frames at 24 fps). A longer file trains on its first 15.083 s only, with a warning.
- The end is padded with silence to the next length H3 takes: 0.917, 1.625, 2.333, 3.042, 3.750, 4.458, 5.167 s, and on in steps of 0.708 s.
- A file under 0.3 s is skipped. A file that is digitally silent stops the run and the message names it.
- If a recording has the same name as a video clip in the same folder, the recording is left out.
- Only the sound of a recording is learned. Its empty video side is not in the loss.

### Mixing with pictures

Recordings, clips and pictures can share a folder. Pictures plus recordings train blocks 20 to 49 by default, as pictures alone do. Video clips train all blocks. If you set the photo layers or blocks yourself (*Photos in a video dataset*), they apply to pictures only: recordings train every layer the LoRA has, as clips do.

### The weight

[Audio loss weight](setting:audio_loss_weight) (default 1.0) sets how much sound counts: `loss = video + audio_loss_weight x audio`. At 0, an H3 clip trains on silence as before and recordings are left out.

### Keeping the sound of a picture LoRA

H3 has no audio-only layers, so a LoRA trained on pictures or silent clips changes layers that also make the sound of its videos. [Audio preservation weight](setting:audio_preservation_weight) (experimental, 0 = off; 0.1 is a start) adds a pass after each batch without sound: the model gets made-up sound at a random noise level on a short silent clip (56 frames) with the batch's captions, and its audio prediction is held to the one it makes there with the LoRA off. [Audio preservation every N steps](setting:audio_preservation_every) runs it less often. The step line shows it as `audio keep`. It costs two small extra forwards and one backward. Not with a full fine-tune or a parallel race. Ported from AkaneTendo25's musubi-tuner; not tested on the real weights.

### Hearing the samples

Clip samples (*Frames per sample* above 1) save an `.mp4` with sound beside the `.webp`. With *Frames per sample* at 1 nothing can be heard: use 56 or more.

### What others report

These are reports from saved Discord logs, not results from this app:

- Voice is often learned faster than looks.
- Many pictures beside few clips can keep the voice from coming through. More speaking clips, or repeats, helped.
- Some lowered the audio weight to 0.5 to 0.7 when the voice overtrained. Others raised it to 2 to 3, with mixed results.
- Reports differ on whether the training adapter slows voice learning.

### Limits

- A training state saved before this version keeps sound off when you resume it.
- Other model families leave recordings out.
- Not run on the real model yet.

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
