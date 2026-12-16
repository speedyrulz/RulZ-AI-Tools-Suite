---
id: module-dropout
title: Module dropout
group: Train
families:
- all
settings:
- module_dropout
replaces: []
dropped: []
summary: Skips whole LoRA layers at random each batch and scales up the ones kept. Drop-LoRA-Path, measured on language models only and not yet measured here.
---
Module dropout skips whole LoRA layers at random. Each training batch, every layer is left out with probability p: it then gives the base model's own output and takes no part in that batch's gradient. The layers kept have their output multiplied by 1 / (1 - p), so on average the LoRA keeps its strength. It is Drop-LoRA-Path (Samar Khanna, November 2026). The author measured it on language models only. It is not yet measured in RulZ AI Trainer, so race it before relying on it.

## Setting

**Module dropout** (`module_dropout`, default 0 = off, range 0 to 0.9). At 0 the run is exactly the run without the setting. 0.1 to 0.3 is the range to try. It may help on a small set that is seen many times, where a LoRA can overfit.

## How it works here

- One draw per batch. The paper draws per example; at batch size 1 the two are the same.
- At least one layer always stays on, so every batch has a gradient.
- The draw comes from its own random stream, seeded from the run seed, the step, the model copy and the batch. No other random number moves, and a retry after an out-of-memory error or a resumed run repeats it. Rows of a race with the same seed share the draw: a layer skipped at 0.1 is also skipped at 0.3.
- Likeness probes, samples, saves and every other render use the whole LoRA. Only training sees the dropped layers.
- A run that uses it trains without `torch.compile` (the log says so), because the layers' strengths change every batch.
- It is not LoRA dropout (`lora_dropout`), which drops values at the adapter's input.
- It has no effect on a fine-tune, which has no LoRA layers.

## Racing it

It can be set per row of a [Configuration race](topic:configuration-race), for example `module_dropout=0`, `module_dropout=0.1` and `module_dropout=0.3` as three rows. It does not change a row's shape, so it also works in a relay race. See [Adapters](topic:adapters).
