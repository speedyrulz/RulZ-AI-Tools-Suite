---
id: ltx-2-5
title: LTX-2.5
group: Models
families:
- ltx-2-5
settings:
- model_source
- audio_loss_weight
- max_token_length
- transformer_quant
replaces:
- LTX-2.5
dropped:
- item: Setting keys reg_weight, keel_face_gain, selftrain_weight, training_maps, training_maps_images and experiment
  reason: named only in the 'not available' list or matched unrelated words
summary: Train text-to-video LoRAs with sound on LTX-2.5 (22B) from the gated diffusers repo, on stills and clips. Experimental, never run on the real model. Separate licence from 2.3.
---
LTX-2.5 (`Lightricks/LTX-2.5-Diffusers`, 22B, 48 dual-stream audio-video blocks) trains text-to-video LoRAs with sound on stills and video clips (8k + 1 frames at 24 fps, 49 is 2 seconds; sizes multiples of 32). Experimental. Never run on the real model: the real 2.5 tensor names have not been seen (checkrun cases `ltx25_stills` and `ltx25_clips_audio`). See also [LTX-2.3](topic:ltx-2-3).

## Source

Hugging Face diffusers repo only (`model_source: hf`, [model_source](setting:model_source)). The default `files` is refused, and the split ComfyUI files in `Lightricks/LTX-2.5` and single files are not supported yet.

The repo is gated: accept the licence on Hugging Face and run `hf auth login` before the first download. Gemma 4 needs `transformers` 5.14.1 or later.

Only these parts are downloaded:

- `transformer_full` (the trainable full model, about 38 GB bf16)
- `connectors`, `vae`, `audio_vae`, `vocoder`
- `text_encoder` (Gemma 4, about 24 GB, used only while captions are cached; `max_token_length` ([max_token_length](setting:max_token_length)) is fixed at 1024)
- `tokenizer` and `scheduler`

Never downloaded: the distilled `transformer/`, the diffusion decoder or the upsamplers.

## Memory

Estimates, not yet measured: transformer bf16 ~38 GB, int8 ~19 GB, nvfp4 ~11 GB. `transformer_quant: auto` ([transformer_quant](setting:transformer_quant)) picks bf16 from 64 GB, int8 from 32 GB, else nvfp4.

## Training

Training is the same as LTX-2.3:

- Clips with sound train video and audio together: `loss = video + audio_loss_weight x audio`, default 1.0. Set it under Dataset / video as **Audio loss weight** ([audio_loss_weight](setting:audio_loss_weight)).
- Silent clips, *Spread* clips and pictures train video only.
- The same 17 target groups apply.

LTX-2.5 was trained on long single-paragraph audio-visual captions and does worse on short ones. Suggested starting points (not set automatically): 512 px, samples 768x512 with 49 frames, rank 32, lr 1e-4.

## Samples

With **Turbo LoRA** on auto, samples use Lightricks' 2.5 distilled LoRA (`ltx-2.5-22b-distilled-lora-450-bf16.safetensors`, 9.7 GB, from the same repo) at 8 steps, CFG 1. This is for samples only and is not merged into the trained LoRA. Off: 30 steps, CFG 3 (audio 7). See [Turbo LoRA](topic:turbo-lora).

Clip samples save `<name>.mp4` with sound beside the animated `.webp`, and the **Samples** tab plays the MP4 with sound where present.

## Not available

LTX-2.5 has 32 px latent cells and no attention token layout, so these are not available:

- region weights / region watch / steer / sweeps, held-out images
- identity loss and alignment, attention localization, training maps
- Keel face gain and `keel5_fb` / `keel3_fb` / Hull
- reward steps, text-embedder training
- image-to-video

## Licence

**LTX-2.x Community License Agreement** (https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x). It is a different licence from 2.3's.

- Free under $10M yearly revenue.
- When you give a 2.5 LoRA to anyone, you must tell them in writing that it is under this agreement.
- A company with $10M or more yearly revenue needs a paid licence from Lightricks before using it, and you may not give it to such a company unless it has one.
- Saved 2.5 LoRAs carry `license`, `license_link` and `license_notice` in their metadata.
