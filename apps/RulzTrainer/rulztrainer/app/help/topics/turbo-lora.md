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

- **Turbo LoRA** (`turbo_lora`, default auto): auto downloads the model's own LoRA, at CFG 1. Other choices are none (empty) or a `.safetensors` path.
- **Turbo LoRA strength** (`turbo_lora_strength`, default 1.0): how strong it is.
- **Low-noise Turbo LoRA file** (`turbo_lora_2`): for Wan 2.2 A14B only. It is the Lightning LoRA of the low-noise expert. `turbo_lora` is the high-noise one's.

Set **Sample steps** (`sample_steps`) to match the LoRA's step count.

## Your own noise levels

Some step-distilled LoRAs come with the exact noise levels they were made for. Type them in **Sample noise levels** (`sample_sigmas`), for example `1.0, 0.75, 0.5, 0.25`. Your training samples then take one step at each level and end at 0, which is added for you. **Sample steps** and the shift are not used while the list is filled in. A list with a number above 1 is read as timesteps from 0 to 1000. Write the numbers with points, not decimal commas.

Empty (the default) keeps the model's own schedule. Likeness probes, held-out photos, self-training pictures and LoRA tests always keep it, so their scores stay comparable. Not for SDXL, Ostris MGIT and MiniMax-H3-Image. Not tested on a GPU yet.

## What auto picks

| Model | Steps |
| --- | --- |
| MOSS-Image | 12 |
| Krea 2, Qwen-Image 2.1, MiniMax H3, SDXL, Ideogram 4 | 8 |
| FIBO 2.0 | 4 |
| Wan 2.2 A14B (T2V and I2V; Lightning LoRAs, one per expert) | 4 |
| LTX-2.3, LTX-2.5 (distilled LoRAs) | 8 |

For Ideogram 4 only, a new setup starts with the turbo LoRA off, though one exists (community reports say it wrecks character LoRAs at CFG 1); a saved setup's own value is never changed. Models not in the table have none. Ideogram 4.6 renders in 12 steps at CFG 1 by itself.

See also [Sampling model](topic:sampling-model), [Turbo LoRA](setting:turbo_lora).
