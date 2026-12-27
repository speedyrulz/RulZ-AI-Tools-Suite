---
id: turbo-lora
title: Turbo LoRA for samples
group: Train
families:
- all
settings:
- turbo_lora
- turbo_lora_strength
- turbo_lora_2
- sample_steps
- sample_sigmas
replaces:
- Turbo LoRA
dropped: []
summary: An optional step-distilled LoRA used only to render samples and probes, never in training. Set Sample steps to match it.
---
A Turbo LoRA is a ComfyUI-format LoRA, for example an 8-step distill. It is applied only while generating sample images and probes. It is never used during the training step.

## Settings

- **Turbo LoRA** (`turbo_lora`, default auto): auto downloads the model's own LoRA. Other choices are none (empty) or a `.safetensors` path.
- **Turbo LoRA strength** (`turbo_lora_strength`): how strong it is.
- **Low-noise Turbo LoRA file** (`turbo_lora_2`): for Wan 2.2 A14B only. It is the Lightning LoRA of the low-noise expert. `turbo_lora` is the high-noise one's.

Set **Sample steps** (`sample_steps`) to match the LoRA's step count.

## Your own noise levels

Some step-distilled LoRAs come with the exact noise levels they were made for. Type them in **Sample noise levels** (`sample_sigmas`), for example `1.0, 0.75, 0.5, 0.25`. Your training samples then take one step at each level and end at 0, which is added for you. **Sample steps** and the shift are not used while the list is filled in. A list with a number above 1 is read as timesteps from 0 to 1000. Write the numbers with points, not decimal commas.

Empty (the default) keeps the model's own schedule. Likeness probes, held-out photos, self-training pictures and LoRA tests always keep it, so their scores stay comparable. Not for SDXL, Ostris MGIT and MiniMax-H3-Image. Not tested on a GPU yet.

## What auto picks

A new setup uses the Fizgig [preview recipe](setting:preview_recipe); a setup saved before 5.32 keeps the Classic one. Probe scores made under different recipes are not comparable.

| Model | Fizgig (new setups): steps, CFG, strength | Classic: steps (CFG 1, strength 1) |
| --- | --- | --- |
| MOSS-Image | 8, CFG 2, 0.6, with Fizgig's SFT Look sampling LoRA | 12 |
| Krea 2 | 10, CFG 1, 0.7 | 8 |
| MiniMax H3 | 6, CFG 1, 0.75 (another turbo LoRA) | 8 |
| SDXL | starts without one: 30 steps at CFG 3 | 8 |
| Qwen-Image 2.1, Ideogram 4 | 8, CFG 1, 1.0 | 8 |
| FIBO 2.0 | 4, CFG 1, 1.0 | 4 |

| Model (both recipes, CFG 1) | Steps |
| --- | --- |
| Wan 2.2 A14B (T2V and I2V; Lightning LoRAs, one per expert) | 4 |
| LTX-2.3, LTX-2.5 (distilled LoRAs) | 8 |

For Ideogram 4 only, a new setup starts with the turbo LoRA off, though one exists (community reports say it wrecks character LoRAs at CFG 1); a saved setup's own value is never changed. Models not in the table have none. Ideogram 4.6 renders in 12 steps at CFG 1 by itself.

Under the Fizgig recipe the likeness probes render as the samples do, at Fizgig's preview size, and some models preview on a distilled [sampling model](topic:sampling-model) instead of a turbo LoRA: Anima on Anima Turbo (10 steps), Z-Image Base on Z-Image Turbo (8 steps), FLUX 3 Klein on the distilled Klein (16 steps), all at CFG 1.

See also [Sampling model](topic:sampling-model), [Turbo LoRA](setting:turbo_lora).
