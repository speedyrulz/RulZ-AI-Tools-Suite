---
id: full-fine-tune
title: Full fine-tune, then extract a LoRA
group: Train
families:
- all
settings:
- finetune
- finetune_save_delta
- finetune_resume
- finetune_extract_ranks
- finetune_rotate_epochs
- finetune_window_gb
- finetune_reserve_gb
- finetune_anchor
- finetune_step_in_backward
- learning_rate
replaces:
- Full fine-tune, then extract a LoRA
dropped:
- item: '''(Train tab, LoRA section)'' placement'
  reason: classic layout only
- item: Setting key reward_lr attached by the pack
  reason: not named in the text
summary: Trains the layers' own weights window by window, then extracts a LoRA from the changes at each save, after Fizgig's fine-tune. Not for Anima, SDXL or Wan 2.2 A14B.
---
*Fine-tune the whole model, then extract a LoRA* ([`finetune`](setting:finetune)) trains the target layers' own weights instead of an adapter, after Fizgig's fine-tune. Each save then extracts a LoRA from the changes. See *Measured* below for what was found.

Not available for Anima, SDXL, or Wan 2.2 A14B (T2V and I2V).

## How it works

- The model stays as loaded (int8, nvfp4 or bf16).
- The layers are grouped into windows of what the card holds.
- One window at a time is held in fp32 and trained for *Epochs per window* ([`finetune_rotate_epochs`](setting:finetune_rotate_epochs), Fizgig: 1). It is then written back as a bf16 delta in RAM and re-quantized.
- A cycle trains every window once. The log lists the plan. The run strip shows the current window.
- Every save extracts a LoRA of the rank or ranks you set ([`finetune_extract_ranks`](setting:finetune_extract_ranks)), at the end of a cycle. Each saved file therefore has every layer trained alike.
- Samples and probes render the fine-tuned model itself.

## Deltas

*Also save the deltas* ([`finetune_save_delta`](setting:finetune_save_delta)) writes `<job>_finetune.safetensors` (2 bytes per weight). Use it to continue from later (*Continue from deltas*, [`finetune_resume`](setting:finetune_resume)), or to extract at other ranks with `python -m rulztrainer.extract_finetune`.

You can continue with fewer targets or blocks. The file's other layers then keep their changes: they stay in the model, do not train, and go into every later save. The log says which. Test LoRAs renders them too. A LoRA run that continues from the saved LoRA with **Blocks** left empty trains all of its blocks.

## Learning rate

When you switch it on and the learning rate is above 5e-5, the learning rate goes to 1e-5 and the optimizer to adafactor. A lower rate stays as it is, and a loaded or restored setup keeps its own values. The weights themselves move, so a LoRA's rate overcooks.

The Wizard recommends 1e-5, after Fizgig. Z-Image and MiniMax-H3-Image get 5e-5, also after Fizgig. FLUX.2 Klein (9B and 4B) gets 2e-6 (since 4.148.0). In the community's logs a Klein fine-tune learned at 1e-6, slowly, and failed at 1e-5. None of these rates is tested in RulZ AI Trainer.

A fine-tune of many concepts loses detail in a low-rank extraction (community reports at rank 128). Raise [`finetune_extract_ranks`](setting:finetune_extract_ranks) for one.

## Measured

Fizgig measured that a LoRA extracted from a fine-tune beat one trained at the same rank, and rank 64 matched the full checkpoint.

## Not allowed together with

A race, data parallel, torch.compile, the weight average, training states, or the region prior.

Related: [Adapters](topic:adapters), [Block swap](topic:block-swap).
