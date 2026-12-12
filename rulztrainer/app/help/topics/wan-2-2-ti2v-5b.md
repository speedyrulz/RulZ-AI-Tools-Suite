---
id: wan-2-2-ti2v-5b
title: Wan 2.2 TI2V-5B
group: Models
families:
- wan-2-2-ti2v-5b
settings: []
replaces:
- Wan 2.2 TI2V-5B
dropped: []
summary: 'Train text-to-video LoRAs on Wan 2.2 TI2V-5B (5B, Apache-2.0) from stills or clips. Two sources: diffusers repo or Comfy-Org single files. Not yet tested on the real model.'
---
Wan 2.2 TI2V-5B (Wan-AI/Wan2.2-TI2V-5B, Apache-2.0, not gated) is a 5B, 30-block video model. Pick **Wan 2.2 TI2V-5B**. It trains text-to-video LoRAs on still images (as one-frame videos) and on video clips (4k + 1 frames at 24 fps, sizes multiples of 32).

Image-to-video is not supported for TI2V-5B. The 14B models (text-to-video and image-to-video, experimental) have their own topic: [Wan 2.2 A14B](topic:wan-2-2-a14b).

## Sources

Two sources work:

- the diffusers repo (`Wan-AI/Wan2.2-TI2V-5B-Diffusers`), or
- Comfy-Org's single files from `Comfy-Org/Wan_2.2_ComfyUI_Repackaged`

The single files are:

- the fp16 transformer (`wan2.2_ti2v_5B_fp16.safetensors`, 10.0 GB)
- the UMT5-XXL text encoder (512 tokens; fp16 11.4 GB, fp8 6.7 GB, or int8 5.7 GB)
- the Wan 2.2 VAE (`wan2.2_vae.safetensors`, 1.4 GB), the same VAE PAN 2 uses, sharing the latent cache

## Memory

Estimates, not yet measured: transformer bf16 ~10 GB, int8 ~5 GB, nvfp4 ~3 GB.

## Samples and LoRAs

Samples render with flow-match Euler at shift 5.0 (40 steps, CFG 5.0), rather than the UniPC sampler Wan's own pipeline uses. This is fine for previews.

LoRAs are saved in ComfyUI's format and load in ComfyUI's Wan 2.2 5B model with **Load LoRA**. Not yet tested on the real model or in ComfyUI.
