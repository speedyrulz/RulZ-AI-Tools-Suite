---
id: flux-3-klein
title: FLUX 3 Klein
group: Models
families:
- flux-3-klein
settings:
- trigger_word
- learning_rate
replaces:
- FLUX 3 Klein
dropped: []
summary: 'Train LoRAs on FLUX-3-Klein-Base (5.5B) from BFL''s int8 ConvRot files on one 16 GB card. BFL''s recipe: rank 32, 1e-4, 4000 steps. No turbo LoRA exists.'
---
FLUX 3 Klein is Black Forest Labs' 5.5B model. Pick **FLUX-3-Klein-Base** as the model. The 16-step distilled **FLUX-3-Klein** samples only.

## Access and files

Black Forest Labs' repos are gated with automatic approval: accept the FLUX Kommunity License on huggingface.co/black-forest-labs/flux-3-image-klein-base once and log in (hf auth login).

The single files come from BFL's own black-forest-labs/flux-3-image-klein-comfy (int8 ConvRot by default):

- the 5.5B diffusion model (5.8 GB)
- the Qwen3-VL-4B text encoder (4.9 GB)
- the Flux2 VAE

One 16 GB card trains it in int8 or in bf16 (9.7 GB; a rank-32 step at 1 MP peaked at 12.2 GB). The Flux2 VAE latents are the ones MOSS-Image and FIBO 2.0 cache, so a dataset cached for those is reused.

## Recipe

BFL's LoRA recipe, which the setup wizard suggests:

- about 20 images at 1 MP with a trigger word ([trigger_word](setting:trigger_word))
- rank 32 / alpha 32
- learning rate ([learning_rate](setting:learning_rate)) 1e-4 with 200 warm-up steps, then constant
- 4000 steps, a checkpoint every 250

Captions should be full scene captions (framing, subject, background, lighting). The model is meant to be prompted through BFL's prompt upsampler, which the trainer does not run.

## Previews

There is no turbo LoRA. A new setup (the Fizgig [preview recipe](setting:preview_recipe)) samples and probes on the distilled black-forest-labs/flux-3-image-klein as the sampling model, 16 steps at CFG 1, probes at 1024 px. It is gated: accept its license on Hugging Face first. Cleared, or in a setup saved before 5.32, Base samples 50 steps at CFG 3.5, which is slow. Probe scores of the two are not comparable. See [Sampling model](topic:sampling-model).

## Using the LoRA

LoRAs are saved under BFL's module names (`diffusion_model.<module>.lora_A / lora_B`, the alpha folded in). ComfyUI's Load LoRA node reads them for both Base and the distilled model, and diffusers' modular pipeline loads them:

```python
import torch
from diffusers import ModularPipeline
pipe = ModularPipeline.from_pretrained("black-forest-labs/flux-3-image-klein")  # or -klein-base: 50 steps, CFG 3.5
pipe.load_components(dtype=torch.bfloat16)
pipe.to("cuda")
pipe.load_lora_weights("output/<job>/<job>.safetensors")
image = pipe(prompt="<trigger>, <a full scene caption>", output="images")[0]
```

BFL suggests a LoRA strength of about 0.75 on the distilled model.

## Licence

The FLUX Kommunity License allows non-commercial use, plus commercial outputs for companies under US$5M revenue. Read it before you share or sell a LoRA.
