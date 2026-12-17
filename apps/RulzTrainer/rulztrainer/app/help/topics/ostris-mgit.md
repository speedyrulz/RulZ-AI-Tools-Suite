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
summary: Train LoRAs on Ostris MGIT, a MaskGIT-style picture model (a preview whose weights will change). Experimental.
---
Ostris MGIT (`ostris/ostris_mgit_preview`, Apache-2.0, not gated) is a picture model that is not a diffusion model. It writes a picture as a grid of codes, and it is trained by hiding some of them and guessing them. Experimental: it trained a person's face in short tests here, and the defaults are ai-toolkit's, not tuned.

The model is a **preview**. Its weights will change, and a LoRA belongs to the weights it was trained on: train again when the model is updated, and keep the file's name or date with the LoRA.

## Model and files

Pick **Ostris-MGIT-Preview**. The download is one file, `ostris_mgit_preview.safetensors` (about 17 GB), with its tokenizer folder. The text side (Qwen3 word table) and the image tokenizer are inside the file. Check the free disk space before the first run.

The model has 36 Qwen3 blocks of width 4096. The LoRA covers the attention (q, k, v, o) and the feed-forward (gate, up, down) of each block. Measured on an RTX 5090 at rank 16, 1 MP and batch 1, previews and probes included:

| Precision | Peak GPU memory | Seconds a step |
| --- | --- | --- |
| bf16 | 19.2 GB | 0.70 |
| int8 | 12.2 GB | 0.55 |
| nvfp4 | 9.2 GB | 0.63 |
| int8, 18 blocks swapped | 8.6 GB | 0.57 |
| nvfp4, 14 blocks swapped | 7.5 GB | 0.61 |

That is with every block checkpointed; the block swap rows were measured without probes. A card with memory to spare keeps more and runs faster (0.50 to 0.55 seconds a step, up to 25 GB). Auto picks bf16 from 22 GB, int8 from 14 GB, and nvfp4 below that.

## How it trains

There is no noise. A training step hides a share of the picture's codes (the "timestep") and the model guesses them. The **reference** timesteps are ostris' recipe: the share is drawn evenly, and **First-step chance** of the steps hide every code, as generation does on its first step.

Besides the guess itself, the guessed codes are decoded to a picture and compared with the real one through a SigLIP 2 model (`google/siglip2-base-patch16-naflex`, downloaded once). That costs about 1.5 GB of GPU memory at 1 MP, and the steps that use it (about 7 in 10) take 70 to 80% longer, so steps vary in length. Set **Picture-feature loss weight** to 0 to turn it off.

## What to expect

On a small set of portraits of one person at the defaults, face likeness rose from 18% (the untrained model) to about 40% after 200 to 600 steps and 45% at step 2000, where a photo's best match among the other photos is typically 84%. Four times the learning rate scored the same. int8 learned as well as bf16; nvfp4 scored lower (28% at step 200, against 37% in bf16 and 42% in int8), but that was one short run, so compare int8 with block swap if your card is small. A prompt without the person kept its picture. These are single runs on one set.

Prompts are cut at 256 tokens. Picture sizes are multiples of 32.

## Previews

Previews and probes render 30 steps at CFG 3.5 on the model itself, picking each hidden code at random: sharply at a low **temperature**. The temperature goes in a line from the first-step value to the last-step value. No turbo LoRA or sampling LoRA exists.

## Readings

The training maps, the region sweeps and the held-out photos work, on the second GPU too and in a race one after another (sweeps only). They only read: training does not change. There is no noise, so a reading hides a share of the picture's codes and counts how well the model guesses them. The levels are named for it: 25%, 50% and 75% of the codes hidden.

A region's number is the part of the code list the model still hesitates between: 1 means no idea, a small number means it knows. "Learned" is how much shorter that list got since the first reading. The maps show one value per image token. Only hidden codes count. The numbers compare between MGIT runs only, not with another model.

In two runs of 1200 steps on photos of one person, the face reached 19% learned on the training photos and 9 to 10% on the held-out ones, and the background stayed near 0. From about step 700 only the training photos kept climbing: from there the LoRA mostly learns those photos. Read a difference under about 1 point as noise. The held-out score does not pick the best checkpoint: it kept creeping up to the end, while likeness was flat from about step 400. Use the likeness probes for that.

## Switched off

These are greyed out with the reason: LoRA Isolation (its trigger-free pass), the region prior, the identity and body losses, reward fine-tuning, the attention and alignment boosters, Keel's feedback optimizers and face gain, Band loss and the min-SNR and sigma weightings, a full fine-tune, edit pairs, video frames, parallel races, the region watch and steering, element boost, EVA start and a trained text projection. The held-out best checkpoint, the held-out stop and Keel's lookahead on the held-out score are off because that score was still rising here after likeness had stopped.

Still on: region weights (face and person), the loss watch, per-photo learning rates, a regularisation dataset, caption dropout, flips, batch and accumulation, the weight average, weight noise, one-after-another races, probes, samples, resume, the training maps, the region sweeps and the held-out photos.

## ComfyUI and licences

Use the LoRA in ComfyUI with the custom nodes at github.com/ostris/ComfyUI-Ostris-MGIT (MGIT Checkpoint Loader and MGIT Sampler). It is saved in ai-toolkit's layout (`diffusion_model.language_model.layers.N...`) and goes in with ComfyUI's normal LoRA loader (model only); bf16 and int8 trained LoRAs were tested there.

The model is Apache-2.0. The training method follows ostris' ai-toolkit (MIT).
