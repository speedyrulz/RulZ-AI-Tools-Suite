---
id: ideogram-4-6
title: Ideogram 4.6
group: Models
families:
- ideogram-4-6
settings:
- batch_size
replaces:
- Ideogram 4.6
dropped: []
summary: Train text-to-image LoRAs on Ideogram 4.6 (9.3B, gated) from ideogram-ai's single files on one 16 GB card. Fizgig's training adapter is on by default since 4.83.0.
---
Ideogram 4.6 is the Ideogram 4 backbone (9.3B, 34 blocks) with a reference-picture path for editing. This release trains text-to-image LoRAs only. Pick **Ideogram-4.6** as the model. For the earlier model see [Ideogram 4](topic:ideogram-4).

## Files and memory

The diffusion model comes as ideogram-ai's single files from ideogram-ai/Ideogram-4.6-dev-Comfy, which is **gated**: accept the Ideogram 4.6 Non-Commercial licence on its Hugging Face page and set a Hugging Face token before downloading.

- int8 ConvRot (9.59 GB) is the default and trains on one 16 GB card.
- bf16 is 18.56 GB. There is no fp8 or nvfp4 file: the trainer makes nvfp4 on load when your card needs it.
- The text encoder is the same Qwen3-VL-8B as Ideogram 4's (Comfy-Org/Qwen-Image-2.1, int8 ConvRot 9.4 GB or bf16 17.5 GB).
- The VAE is the Flux2 VAE. Both come from ungated repos.

Auto picks bf16 from 30 GB of card memory, int8 from 15 GB, else nvfp4.

## Captions

- Plain `.txt` captions go to the text encoder as written (4.6 reads plain prompts), not wrapped into JSON as for Ideogram 4.
- Ideogram's guide says JSON captions train best for text-to-image. A same-name `.json` caption wins over the `.txt`, as it does for Ideogram 4.
- A dropped caption and the negative prompt are the empty prompt run through the chat template.
- Ideogram 4's warnings about plain captions do not apply.

## Setup the wizard picks

Ideogram's recipe and Fizgig's values, none run in RulZ AI Trainer yet:

- a LoRA of rank 16 with alpha 16 (a character: see below)
- AdamW8bit at 1e-4 (Fizgig's tested Fast preset used rank 16 at 1e-4 to 2e-4; Ideogram's own recipe is rank 256, AdamW at 1e-5, batch 48 on 8 GPUs)
- *reference* timesteps (Ideogram's official 4.6 distribution: logit-normal, mean 1 shifted by the picture's size, std 1)
- for a character (since 4.147.0, after the community's 4.6 character runs): rank 128 with alpha 128, plain AdamW at 1e-5 (adamw8bit on a card under 22 GB), 1024 px (was 512 + 768 px), 4000 to 7000 steps. AdamW8bit at 1e-4 burnt and distorted a character very quickly; the best real-person runs trained rank 128 at 1e-5 and 1024 px only, with no overbaking at 5000 steps
- batch size ([batch_size](setting:batch_size)) 1
- no turbo LoRA (none exists)

## Previews

Previews render 12 steps at CFG 1, how Ideogram samples 4.6 (its V4_6_TURBO_12 preset): one pass per step, no unconditional model. The negative prompt is not used at CFG 1.

## Training adapter

On by default since 4.83.0. *auto* downloads Fizgig's `fizgig_ideogram_4.6_training_adapter_v2.safetensors` (rank 4, 21 MB; v2 since 4.154.0, as in Fizgig) from ShootTheSound/Fizgig-Ideogram-4.6-Training-Adapter. It stays on at strength 1 while your LoRA trains, off for samples and probes, never in your saved file.

Fizgig's test (24 photos of one person): close-up likeness at epoch 20 was 81.8 with it and 71.4 without, and skin kept its texture instead of going smooth. The two met by epoch 70. That test used v1; against v1, v2 kept more skin texture and followed the lighting better, and v1 was a little ahead on likeness. Not compared in RulZ AI Trainer yet.

- v1 (`fizgig_ideogram_4.6_training_adapter.safetensors`, rank 16, 85 MB) is still in the same repo: download it and set *Training adapter* to the file to use it.

- A full fine-tune keeps it on too, as Fizgig trains it: never in the fine-tune's saved changes or the LoRA extracted from them.
- To train without one, set *Training adapter* to *none*.
- ostris' adapter (ai-toolkit trains with it) can be tried instead: download `ideogram46_training_adapter_v1.safetensors` from ostris/ideogram_4_training_adapter, set *Training adapter* to *file* and pick it.

## Saved LoRAs

LoRAs are saved with the same layout as Ideogram 4's. ComfyUI needs Ideogram 4.6 support to load them.

## Not supported yet

Edit (before/after) training and slider LoRAs. A full fine-tune is untested.

## Licence

Ideogram 4.6 is under the Ideogram 4.6 Non-Commercial licence (huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy/blob/main/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL). Read it before sharing a LoRA or using images commercially.
