---
id: p-h3-image
title: P-H3-Image
group: Models
families:
- p-h3-image
settings: []
replaces:
- P-H3-Image
dropped:
- item: Setting key experiment that the pack attached
  reason: it matched the word 'experimental' and is unrelated
summary: PrunaAI's 8-step, guidance-free MiniMax H3 image fine-tune. Trains text-to-image LoRAs with a training adapter; needs model split or block swap. Experimental.
---
P-H3-Image is PrunaAI's MiniMax H3 fine-tune for still images: the same 33B transformer, made to render in 8 steps with no guidance, with a small Qwen3-VL-4B text encoder and a VAE that decodes one frame.

Pick **P-H3-Image**. It trains text-to-image LoRAs (edit training with control images is not supported here) that load in ComfyUI on PrunaAI's files. This is experimental: nothing has been measured on it yet. See also [MiniMax H3](topic:minimax-h3).

## Files and memory

The single files come from PrunaAI/P-H3-Image-Comfy:

- the transformer in *int8 ConvRot* (21.2 GB, already pruned, with Pruna's LoRA merged in; bf16 40.5 GB)
- the text encoder with its text connector (int8 5.1 GB, bf16 9.1 GB)
- the VAE (5.6 GB)

Memory is as for MiniMax H3: two 16 GB cards in **model split**, or one with **block swap**. The text encoder fits one card.

## Training adapter and samples

The model is step- and guidance-distilled, so the **training adapter** is on by default: ostris' P-H3-Image adapter (what ai-toolkit trains it with). It is on while your LoRA trains, off for samples and probes, and never saved into the file.

Samples render on its own 8-step grid at CFG 1. It is tuned for 4-8 MP output: 1 MP previews show more artifacts than the finished LoRA will at full size.

## Using the LoRA

LoRAs are saved in H3's layout (`diffusion_model.blocks.N.attn.qkv_proj.lora_A/B`, alpha = rank), which ComfyUI's Load LoRA reads on PrunaAI's P-H3-Image files.

## Licence

P-H3-Image is under the MiniMax H3 Community License Agreement (its Qwen parts under Apache 2.0). Users in the USA, EU, UK and South Korea need a license from MiniMax first, and products built on it show "Powered by MiniMax H3".
