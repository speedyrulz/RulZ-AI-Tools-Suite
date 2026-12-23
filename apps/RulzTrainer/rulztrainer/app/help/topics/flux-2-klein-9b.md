---
id: flux-2-klein-9b
title: FLUX.2 Klein 9B
group: Models
families:
- flux-2-klein-9b
settings:
- learning_rate
- timestep_sampling
replaces:
- FLUX.2 Klein 9B
dropped: []
summary: Train text-to-image LoRAs on FLUX-2-Klein-9B-Base from BFL's fp8 single files. Auto quantizes by GPU memory. Previews take 20 steps, or 4 on the distilled model.
---
FLUX.2 Klein 9B trains text-to-image LoRAs; the model's editing mode is not trained here. Pick **FLUX-2-Klein-9B-Base** as the model. The 4-step distilled **FLUX-2-Klein-9B** is for samples.

## Access and files

Black Forest Labs' repos are gated with automatic approval: accept the FLUX Non-Commercial License on huggingface.co/black-forest-labs/FLUX.2-klein-base-9b-fp8 once and log in (hf auth login).

The single files are:

- BFL's fp8 diffusion model (8.9 GB; bf16 is 17 GB)
- Comfy-Org/Flux-2-Klein-9B's Qwen3-8B text encoder
- the Flux2 VAE

The text encoder and VAE are not gated.

## Quantization

There is no int8 release: the file is read up to bf16 and Auto quantizes it for your GPU memory:

- nvfp4 below 18 GB
- int8 from 18 GB
- bf16 from 30 GB

The latents are the ones MOSS-Image, FIBO 2.0 and FLUX 3 Klein cache, so a dataset cached for those is reused. See [Quantization](topic:quantization).

## Wizard recipe

The wizard suggests Fizgig's full-model recipe:

- rank 16, alpha 16
- learning rate ([learning_rate](setting:learning_rate)) 1e-4
- its flux2_shift noise levels (Timestep sampling ([timestep_sampling](setting:timestep_sampling)): reference)

## Blocks

All 32 blocks are trainable. In Blocks, 0-7 are the double blocks and 8-31 the single blocks. Fizgig finds style and composition mostly in blocks 0-9 and identity in 9-24. q, k and v are one fused layer, and a single block fuses its attention and feed-forward projections, so those target groups overlap there.

## Previews

Previews on Base take 20 steps at CFG 3.5, without a turbo LoRA: about 12 seconds per 1 MP picture on an RTX 5090. Probing every few epochs instead of every one keeps a run fast.

For quicker previews, set the distilled black-forest-labs/FLUX.2-klein-9B as the sampling model (4 steps, CFG 1). See [Sampling model](topic:sampling-model).

Before 4.170.2, Auto used vafipas663's turbo LoRA at strength 1, which turned every preview into scraps. A setup saved then still has its 4 steps at CFG 1: set samples and probes to 20 steps, CFG 3.5. See [Turbo LoRA](topic:turbo-lora).

## Using the LoRA

LoRAs are saved under BFL's module names (`diffusion_model.<module>.lora_A / lora_B`, the alpha folded in), the layout ai-toolkit writes. ComfyUI's Load LoRA node reads it for Base and the distilled model, and diffusers' Flux2KleinPipeline converts it.

The FLUX Non-Commercial License covers non-commercial use: read it before you share or sell a LoRA.
