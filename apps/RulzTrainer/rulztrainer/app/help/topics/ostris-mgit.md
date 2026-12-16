---
id: ostris-mgit
title: Ostris MGIT
group: Models
families:
- ostris_mgit
settings:
- mgit_first_step_chance
- mgit_feature_weight
- mgit_feature_cutoff
- mgit_temperature
- mgit_temperature_end
replaces: []
dropped: []
summary: Train LoRAs on Ostris MGIT, a MaskGIT-style picture model (a preview whose weights will change). Experimental, never run on the real model here.
---
Ostris MGIT (`ostris/ostris_mgit_preview`, Apache-2.0, not gated) is a picture model that is not a diffusion model. It writes a picture as a grid of codes, and it is trained by hiding some of them and guessing them. Experimental: it was never run on the real model in RulZ AI Trainer, so check the first samples.

The model is a **preview**. Its weights will change, and a LoRA belongs to the weights it was trained on: train again when the model is updated, and keep the file's name or date with the LoRA.

## Model and files

Pick **Ostris-MGIT-Preview**. The download is one file, `ostris_mgit_preview.safetensors` (about 17 GB), with its tokenizer folder. The text side (Qwen3 word table) and the image tokenizer are inside the file. Check the free disk space before the first run.

The model has 36 Qwen3 blocks of width 4096. The LoRA covers the attention (q, k, v, o) and the feed-forward (gate, up, down) of each block. The memory plan counts about 14 GB in bf16, 7 GB in int8 and 4 GB in nvfp4 for the blocks and code layers (estimated from the file's shapes, not measured). Auto picks bf16 from 22 GB, int8 from 12 GB, and nvfp4 below that.

## How it trains

There is no noise. A training step hides a share of the picture's codes (the "timestep") and the model guesses them. The **reference** timesteps are ostris' recipe: the share is drawn evenly, and **First-step chance** of the steps hide every code, as generation does on its first step.

Besides the guess itself, the guessed codes are decoded to a picture and compared with the real one through a SigLIP 2 model (`google/siglip2-base-patch16-naflex`, downloaded once). That needs several GB more GPU memory at 1 MP; set **Picture-feature loss weight** to 0 to turn it off.

Prompts are cut at 256 tokens. Picture sizes are multiples of 32.

## Previews

Previews and probes render 30 steps at CFG 3.5 on the model itself, picking each hidden code at random: sharply at a low **temperature**. The temperature goes in a line from the first-step value to the last-step value. No turbo LoRA or sampling LoRA exists.

## Switched off

These are greyed out with the reason, because the model has no noise level or velocity for them to use: LoRA Isolation (its trigger-free pass), the region prior, the identity and body losses, reward fine-tuning, the attention and alignment boosters, the training maps, Keel's feedback optimizers and face gain, Band loss and the min-SNR and sigma weightings, a full fine-tune, edit pairs, video frames, parallel races, the region watch and steering, element boost, held-out photos, EVA start and a trained text projection.

Still on: region weights (face and person), the loss watch, per-photo learning rates, a regularisation dataset, caption dropout, flips, batch and accumulation, the weight average, weight noise, one-after-another races, probes, samples and resume.

## ComfyUI and licences

Use the LoRA in ComfyUI with the custom nodes at github.com/ostris/ComfyUI-Ostris-MGIT (MGIT Checkpoint Loader and MGIT Sampler). It is saved in ai-toolkit's layout (`diffusion_model.language_model.layers.N...`).

The model is Apache-2.0. The training method follows ostris' ai-toolkit (MIT).
