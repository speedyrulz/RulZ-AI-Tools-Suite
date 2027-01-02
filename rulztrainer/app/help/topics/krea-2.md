---
id: krea-2
title: Krea 2
group: Models
families:
- krea-2
settings:
- sample_cfg
replaces:
- Krea 2
dropped: []
summary: Train Krea 2 LoRAs on Krea-2-Raw (about 35 GB, gated) and preview them on Krea-2-Turbo. Text fusion and the attention gate train by default.
---
Krea 2 is a 12B image model. Train on Krea-2-Raw, the checkpoint Krea publishes for training, and use the LoRA on Krea-2-Turbo.

## Getting the model

Pick **Krea-2-Raw** as the model. It is the gated `krea/Krea-2-Raw` repo, about 35 GB: accept the Krea 2 Community License on Hugging Face and log in with `hf auth login` first.

Raw LoRAs are meant for **Krea-2-Turbo**, the 8-step distill, as Krea's own Krea-2 LoRAs are.

## Previews

A new setup samples and probes as Fizgig does: on the trained Raw model with the Turbo LoRA at strength 0.7, 10 steps at CFG 1, the probes at 1024 px. A setup saved before 5.32 keeps its own (the Turbo LoRA at strength 1, 8 steps, probes at 512 px); scores of the two are not comparable.

You can also set `krea/Krea-2-Turbo` as the *sampling model* (**All settings**, Previews and saving) with 8 steps and CFG 1. This previews the LoRA the way it will be used and is much faster than sampling Raw (28-52 steps with guidance). See [Sampling model](topic:sampling-model).

*Sample CFG* ([sample_cfg](setting:sample_cfg)) uses the same convention for every model (1 = off). Krea's own guidance scale g is CFG g + 1 here: Krea's 3.5 for Raw is 4.5.

## Memory

The 12B transformer is 25 GB in bf16. *Diffusion model quant* `auto` picks:

- int8 (13.5 GB) when the GPUs it runs on have 22 GB or more together: one 24 GB card, or two 16 GB cards with *model split*
- nvfp4 (about 8 GB) on a single 16 GB card

## Single ComfyUI files

Krea 2 also loads from **single ComfyUI files** (Model, "Single safetensors files"):

- the diffusion model (bf16, scaled fp8, int8 or nvfp4, finetunes and Turbo included)
- the Qwen3-VL-4B text encoder
- the Qwen-Image VAE

No Hugging Face repo is needed when all three are given. Pick Krea-2-Raw as the model so the page's Krea settings show. A file name containing "turbo" marks the distilled model. The sampling model can be a Turbo single file too.

## What trains by default

Krea 2 LoRAs train the attention gate and the **text fusion** blocks by default, on top of the usual attention and feed-forward layers. The usual recipe leaves text fusion under-trained: boosting it on finished LoRAs lifted likeness 2-7 points in Fizgig's tests. Untick *text_fusion* / *attn_gate* under Adapter, Layer groups (LoRA, Target layers in the classic UI), for the old set. ComfyUI loads both.

Tick *text_in* there to train the text projection too: the two layers that bring the text features into the main blocks. It is off by default. Before, it trained only as part of *embed*, together with the image and timestep layers and the final layer. diffusion-pipe trains it on Krea 2 and reports better results, without numbers. Not measured here, so race it against the default first. ComfyUI loads it.

## Using the LoRA

Krea 2 LoRAs are saved in the diffusers / PEFT format, with the same module names as Krea's published LoRAs:

```python
from diffusers import Krea2Pipeline
pipe = Krea2Pipeline.from_pretrained("krea/Krea-2-Turbo", torch_dtype=torch.bfloat16).to("cuda")
pipe.load_lora_weights("output/<job>/<job>.safetensors")
image = pipe("<trigger>, ...", num_inference_steps=8, guidance_scale=0.0).images[0]
```
