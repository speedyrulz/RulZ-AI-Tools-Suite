---
id: minimax-h3-image
title: MiniMax-H3-Image
group: Models
families:
- minimax-h3-image
settings:
- timestep_shift
replaces:
- MiniMax-H3-Image
dropped:
- item: Setting key experiment that the pack attached
  reason: it matched the word 'experimental' and is unrelated
summary: MiniMax's own 6-step image model (H3 without audio, 4 to 20 MP). Trains text-to-image LoRAs with reference timesteps and a training adapter. Experimental.
---
MiniMax-H3-Image is MiniMax's own image model: the H3 transformer (33B) without its audio stream, made to render in 6 steps with no guidance, at 4 to 20 megapixels (a token covers 32 x 32 px).

Pick **MiniMax-H3-Image**. It trains text-to-image LoRAs (edit training with reference images is not supported here) that load in ComfyUI on Comfy-Org's files. This is experimental: nothing has been trained on it here yet. See also [MiniMax H3](topic:minimax-h3).

## Files and memory

The single files come from Comfy-Org/MiniMax-H3-Image. The transformer comes in:

- *int8 ConvRot* (21.0 GB, already pruned)
- *bf16* (40.2 GB)
- *w4a8* (12.5 GB): ComfyUI's 4-bit file, read into the int8 weights it stands for, so it is a smaller download that takes the same memory as int8

The image VAE is 1.2 GB. The text encoder is MiniMax H3's own Qwen3-VL-32B file (int8 27.1 GB or NVFP4 15.7 GB), so a copy downloaded for H3 is used again.

Memory is as for MiniMax H3: two 16 GB cards in **model split**, or one with **block swap**.

## Timesteps

The model has one output head for each of its 6 sampling steps, each made for the one noise level of its step. *Reference* timesteps (the wizard's suggestion) train on exactly those 6 noise levels, each through its own head and drawn evenly unless a clean-end share is set (it changes how often each level is drawn, not the levels), as ai-toolkit trains the model. Timestep shift ([timestep_shift](setting:timestep_shift)), the sigma range and clean share do not move them. The other timestep choices train at noise levels in between, which sampling never uses. Only the undistill adapter below is made for them.

## Training adapter

The model is step- and guidance-distilled, so the **training adapter** is on by default. Since 4.93.0 it is Fizgig's MiniMax-H3-Image adapter (0.15 GB, downloaded); without it Fizgig's LoRAs drew people as caricatures. ostris' adapter, the one ai-toolkit trains it with, still works as a file. It is on while the LoRA trains and off for samples and probes, and stays on in a full fine-tune.

circlestone-labs' **undistill adapter** works as a file too. It was made so that the 6 heads take any noise level, and diffusion-pipe trains the model with it. To use it:

- Download `minimax_h3_image_undistill_lora.safetensors` (0.62 GB) from `circlestone-labs/MiniMax-H3-Image-Undistill-Lora`.
- Set *Training adapter* to a file and pick it ([training_adapter](setting:training_adapter)).
- Train with *logit_normal* timesteps (mean 0, std 1), timestep shift 1, and pictures of 1 MP or more.

Not tested on a GPU here, and not compared with Fizgig's adapter.

## Samples

Samples render its own 6 steps at CFG 1. MiniMax's pipeline renders anything under 4 MP on a 4 MP canvas and scales it down. Here a preview renders at the size you set, so set the sample resolution to 4 MP to judge the LoRA at the model's real quality.

## Using the LoRA

LoRAs are saved in H3's layout (`diffusion_model.blocks.N.attn.qkv_proj.lora_A/B`, alpha = rank), which ComfyUI's Load LoRA reads on the MiniMax-H3-Image files.

## Licence

MiniMax-H3-Image is under the MiniMax-H3-Image Community License Agreement. It excludes the USA, EU, UK and South Korea unless MiniMax authorizes it (platform.minimax.io/license). Authorization is also required above 1 million USD of annual revenue or to offer the model as a hosted service. A LoRA is a Model Derivative: share it with a copy of the agreement and its NOTICE file.
