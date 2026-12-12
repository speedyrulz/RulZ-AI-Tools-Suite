---
id: weight-average
title: Weight average
group: Train
families:
- all
settings:
- lora_ema
replaces:
- Weight average
dropped:
- item: '''Saving & samples'' placement'
  reason: classic layout only
summary: A running average of the LoRA is used for checkpoints, samples and likeness probes while training continues on the raw weights.
---
The weight average smooths the LoRA over recent images. It is on by default. Turn it off only if you want checkpoints that are the raw weights at that step.

## How it works

**Weight average decay** (`lora_ema`, default 0.98, 0 = off) keeps a running average of the LoRA. Checkpoints, samples and likeness probes use this average. Training goes on with the raw weights.

The average covers about the last 1 / (1 - decay) images. That is 50 at 0.98.

Training states keep both the raw weights and the average. See [Training states](topic:training-states).

## What Fizgig measured

- 0.98 gave 5 likeness points more than no average late in a run, with half the swing between checkpoints.
- Longer averages (0.995) lag behind.

## Limits

It is not kept for Wan 2.2 T2V-A14B and I2V-A14B (the setting is ignored there).

See also [Weight average decay](setting:lora_ema).
