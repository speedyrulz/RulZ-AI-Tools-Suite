---
id: ltx-2-3
title: LTX-2.3
group: Models
families:
- ltx-2-3
settings:
- audio_loss_weight
- max_token_length
- transformer_quant
replaces:
- LTX-2.3
dropped:
- item: Setting keys reg_weight, keel_face_gain, selftrain_weight, training_maps, training_maps_images and experiment
  reason: named only in the 'not available' list or matched unrelated words
summary: Train text-to-video LoRAs with sound on LTX-2.3 (22B) from single files, on stills and clips. Experimental, not yet tested in ComfyUI. LTX-2 Community License.
---
LTX-2.3 (`Lightricks/LTX-2.3`, 22B, 48 dual-stream audio-video blocks) trains text-to-video LoRAs with sound on stills and video clips (8k + 1 frames at 24 fps, 49 is 2 seconds; sizes multiples of 32). Experimental. Not yet tested on the real model or in ComfyUI (checkrun cases `ltx23_stills` and `ltx23_clips_audio`). See also [LTX-2.5](topic:ltx-2-5).

## Files

Single files only:

- the all-in-one `ltx-2.3-22b-dev.safetensors` (46.1 GB bf16; holds the transformer, video VAE, audio VAE and vocoder), or
- `ltx-2.3-22b-dev-fp8.safetensors` (29.1 GB, from `Lightricks/LTX-2.3-fp8`)

The nvfp4 file is refused (unsupported format). `transformer_quant` ([transformer_quant](setting:transformer_quant)) quantizes on load (int8 / nvfp4) as for other families.

Text encoder: Gemma 3 12B from `Comfy-Org/ltx-2` `split_files/text_encoders/` as `fp8_scaled` (13.2 GB, default), `bf16` (24.4 GB) or `fp4_mixed` (9.4 GB). It runs only while captions are cached, the tokenizer comes from that file, and `max_token_length` ([max_token_length](setting:max_token_length)) is fixed at 1024.

## Memory

Estimates, not yet measured: transformer bf16 38.0 GB, fp8 21.0 GB, int8 on load ~19 GB, nvfp4 ~11 GB.

## Training

Clips with sound train video and audio together: `loss = video + audio_loss_weight x audio`, default 1.0. Set it under Dataset / video as **Audio loss weight** ([audio_loss_weight](setting:audio_loss_weight)).

Clips without a sound track, clips in *Spread over the whole video* mode, and pictures train video only, leaving the audio layers untouched on those batches. The dataset log reports `Clips with sound: N of M`.

Suggested starting points (not set automatically): 512 px, samples 768x512 with 49 frames, rank 32, lr 1e-4.

## Samples

With **Turbo LoRA** on auto, samples use Lightricks' distilled LoRA (`ltx-2.3-22b-distilled-lora-384.safetensors`, 7.6 GB, downloaded once) at 8 steps, CFG 1. This is for samples only and is not merged into the trained LoRA. Off: 30 steps, CFG 3 (audio 7). See [Turbo LoRA](topic:turbo-lora).

Clip samples save `<name>.mp4` with sound beside the animated `.webp`, and the **Samples** tab plays the MP4 with sound where present.

LoRAs are saved in Lightricks' format (`diffusion_model.<name>.lora_A/B`) for ComfyUI's LTX-2 workflows (not yet tested in ComfyUI).

## Not available

LTX-2.3 has 32 px latent cells and no attention token layout, so these are not available:

- region weights / region watch / steer / sweeps, held-out images
- identity loss and alignment, attention localization, training maps
- Keel face gain and `keel5_fb` / `keel3_fb` / Hull
- reward steps, text-embedder training

## Licence

**LTX-2 Community License Agreement**: free under $10M yearly revenue (companies with $10M or more need a paid licence). LoRAs are derivatives and must be shared under the same licence with a full copy and its use restrictions. Saved LoRAs carry the licence text in their metadata.
