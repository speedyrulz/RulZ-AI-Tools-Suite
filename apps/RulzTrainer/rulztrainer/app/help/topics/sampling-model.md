---
id: sampling-model
title: Sampling model
group: Train
families:
- all
settings:
- sample_model_path
- sample_model_quant
replaces:
- Sampling model
dropped: []
summary: Render samples with a different checkpoint than the one you train on, for example train on Base and preview on SFT.
---
A sampling model is an optional second checkpoint used to render samples and probes. It is ignored for a full fine-tune. Use it when the model you train on is not the one you want to preview with.

## How it works

Set **Sampling model** (`sample_model_path`) to a `.safetensors` file, a diffusers folder or a repo id. The trained LoRA is copied onto it before each sampling pass. The training model waits in system RAM meanwhile.

Example: train on Base, preview on SFT.

**Sampling model quant** (`sample_model_quant`, default auto) sets how the sampling model is stored in memory: auto, none, int8, int8_convrot or nvfp4. SDXL has no nvfp4.

## Models that start with one

A new setup sets a distilled sampling model by itself for these models, all at CFG 1:

| Model you train | Sampling model | Steps |
| --- | --- | --- |
| Anima | Anima Turbo | 10 |
| Z-Image Base | Z-Image Turbo | 8 |
| FLUX 3 Klein Base | the distilled FLUX 3 Klein (gated) | 16 |
| FLUX.2 Klein 9B Base | the distilled FLUX.2 Klein 9B (gated) | 4 |

Anima's prompts are cached with Turbo's own adapter. Anima 2.9B has no distilled model and previews on itself.

Krea 2 previews on the model you train, with its turbo LoRA. To preview on Krea 2 Turbo, set `krea/Krea-2-Turbo` here yourself.

## Limits

Not available for Wan 2.2 T2V-A14B and I2V-A14B: the pair has two transformers, and a sampling model is one. For those, use the Lightning LoRA pair instead. See [Turbo LoRA](topic:turbo-lora).

See also [Sampling model](setting:sample_model_path).
