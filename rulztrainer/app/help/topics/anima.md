---
id: anima
title: Anima
group: Models
families:
- anima
settings: []
replaces:
- Anima
dropped: []
summary: Train LoRAs on CircleStone Labs' 2B anime model Anima (Base), preview on Anima Turbo. Runs on 8 GB cards and up. Not yet run on the real model.
---
Anima is CircleStone Labs' 2B anime and illustration model (`circlestone-labs/Anima`, not gated). Pick it for anime or illustration LoRAs. Not yet run on the real model.

## Model and files

Pick **Anima** and train on the Base file: the model card says LoRAs should be trained on Base.

The single files are:

- the DiT (4.0 GB)
- the Qwen3 0.6B text encoder (1.1 GB)
- the Qwen-Image VAE (0.24 GB, the one Krea 2 uses)

That is about 5.4 GB. An 8 GB card and up trains it. Fizgig's peaks at 1 MP with previews were 8.9 GB bf16, 7.3 GB int8 and 6.6 GB 4-bit; not measured here.

## Captions

Anima reads danbooru tags or prose. The card's prefix is `masterpiece, best quality, score_7, safe,`.

## Previews on Anima Turbo

Previews render on **Anima Turbo** (10 steps, CFG 1), where the card says to generate. The Wizard sets `circlestone-labs/Anima-Turbo` as the *sampling model* (4.0 GB, downloaded) and your Base LoRA is copied onto it. See [Sampling model](topic:sampling-model).

Turbo's LLM adapter is not Base's, and the trainer caches the adapter's output with every caption. So the sample and probe prompts are cached a second time with Turbo's text encoder (a short pass; the training captions keep Base's).

Clear the sampling model to preview on Base: 20 steps at CFG 4.5, with the card's negative prompt.

A new setup (the Fizgig [preview recipe](setting:preview_recipe)) starts on Turbo and probes on it too, at 1024 px. A setup saved before 5.32 keeps its own values; probe scores of the two are not comparable.

## Anima 2.9B

**Anima 2.9B** is Gazingstars123's preview (40 blocks, not affiliated with CircleStone Labs). It is the same family: pick **Anima-2.9B**.

- A LoRA trained on it loads on 2.9B, not on Anima Base, and the other way round.
- A file with more blocks than the model has is refused.
- Anima Turbo has 28 blocks, so 2.9B previews render on itself.

## Limits

- The LLM adapter is never a LoRA target: its output is baked into the cached text.
- A full fine-tune, LoKr, OFT, BOFT and DoRA (the file is kohya's plain LoRA layout), a trained text projection and a quantized text encoder are not available.
- fp8 files are refused (they train badly).

## Saved LoRAs and licence

LoRAs are saved in kohya's layout (`lora_unet_blocks_0_self_attn_q_proj.lora_down.weight`, with alpha), which ComfyUI loads.

Anima is under the CircleStone Labs Non-Commercial License (NVIDIA's Open Model License beneath it). A LoRA trained on it is a derivative under the same licence. Images made with it may be used commercially.
