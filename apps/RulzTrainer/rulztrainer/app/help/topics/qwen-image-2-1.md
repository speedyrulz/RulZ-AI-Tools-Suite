---
id: qwen-image-2-1
title: Qwen-Image 2.1
group: Models
families:
- qwen-image-2-1
settings:
- learning_rate
replaces:
- Qwen-Image 2.1
dropped: []
summary: Train text-to-image LoRAs on Qwen-Image 2.1 from Comfy-Org's int8 files on one 16 GB card. The training adapter is needed to avoid collapse. Non-commercial licence.
---
Qwen-Image 2.1 trains text-to-image LoRAs only (no edit LoRAs from before / after pairs for now). Pick **Qwen-Image-2.1** as the model.

## Files and memory

By default it comes as Comfy-Org's single files (Comfy-Org/Qwen-Image-2.1, int8 ConvRot):

- the 7B diffusion model (7.3 GB)
- the Qwen3-VL-8B text encoder (9.4 GB, used for caching and then unloaded)
- its RGBA VAE

One 16 GB card trains it. Training images are bucketed on a 32 px grid, because the model's image tokens come in 2x2 groups.

## Training adapter

The **training adapter** (LoRA, *Training adapter*, `auto`) is Fizgig's. It is a small LoRA that stays on while your LoRA trains and off for samples and probes, and is never saved into your file.

Fizgig measured that Qwen-Image 2.1 LoRAs trained without one collapse into texture or wobble part-way, with nothing in the loss to warn you (likeness 77 with it, 56 without).

Fizgig's recipe, which the setup wizard suggests:

- 0.5 MP
- rank 8, learning rate ([learning_rate](setting:learning_rate)) 2e-4
- rank 16 for big or mixed datasets, at half the rate
- EMA 0.98

## Samples

Samples render with Comfy-Org's **Turbo LoRA** (8 steps, CFG 1, the Turbo checkpoint's own schedule). Without it, a new setup (the Fizgig [preview recipe](setting:preview_recipe)) samples 25 steps at CFG 3 with Fizgig's negative prompt, and probes at 1024 px. A setup saved before 5.32 samples 25 steps at CFG 1 and probes at 512 px; probe scores of the two are not comparable. See [Turbo LoRA](topic:turbo-lora).

## Using the LoRA

LoRAs are saved in the diffusers / PEFT format. ComfyUI's LoRA loader maps them (the feed-forward's gate and up halves onto its fused layer), and so does diffusers:

```python
from diffusers import QwenImage21Pipeline
pipe = QwenImage21Pipeline.from_pretrained("Qwen/Qwen-Image-2.1-Turbo", torch_dtype=torch.bfloat16).to("cuda")
pipe.load_lora_weights("output/<job>/<job>.safetensors")
image = pipe("<trigger>, ...").images[0]
```

## Licence

Qwen-Image 2.1 is under the Qwen Research License: non-commercial use unless Qwen grants more. A shared LoRA must say "Built with Qwen".
