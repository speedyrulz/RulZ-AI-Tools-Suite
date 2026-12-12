---
id: training-length
title: Training length and learning rate
group: Train
families:
- all
settings:
- steps
- batch_size
- gradient_accumulation
- learning_rate
- lr_scheduler
- lr_min_factor
- lr_cycles
- warmup_steps
- warmup_fraction
- lr_alpha_scale
replaces: []
dropped: []
summary: How many steps a run takes, how many pictures each step holds, and how the learning rate changes over the run.
---
These settings set the length of a run and the path of its learning rate. They are the first ones to check when a run is too short, too slow or overcooked. The [optimizer](topic:optimizers) chosen decides which of them apply.

## Length of a step

- **Steps** (`steps`, default 2000): how many training steps the run takes.
- **Batch size** (`batch_size`, default 1): pictures trained in one pass of the model. More uses more memory.
- **Grad accumulation** (`gradient_accumulation`, default 1): passes added up before each step, for a bigger effective batch.

One step trains Batch size x Grad accumulation pictures, times the GPUs in data parallel. Keel's consensus gate needs gradient accumulation of 2 or more (see [Keel](topic:optimizers-keel)).

## Learning rate

**Learning rate** (`learning_rate`, default 1e-4) is how far each step moves the adapter. Automagic and Keel only start from it; Hull uses its own step.

**Scale LR to alpha = rank** (`lr_alpha_scale`, off): for a LoRA, LoHa or GLoRA, take the learning rate as the rate at alpha = rank and train at the rate x rank / alpha, with weight decay divided by the same factor. A LoRA whose alpha differs from its rank then acts like one at alpha = rank. It is close to that, not identical, with Adam-type optimizers. Off: the learning rate is used as set. It does nothing with Automagic, Keel or Hull (judged by the optimizer that actually trains: isolation trains an Automagic or Keel selection with AdamW, so scaling can apply there), on a fine-tune, with LoKr, OFT, BOFT, HRA or the combined adapter kinds, or when alpha equals rank.

## Schedule

**LR schedule** (`lr_scheduler`, default `constant`):

- `constant` keeps the rate.
- `cosine`, `linear` and `rex` fall from the rate toward the final share, reaching it at the end of the run. `rex` stays higher for longer, then drops fast.
- `cosine_restarts` runs the cosine fall several times, jumping back to the full rate each time.

**Final lr share** (`lr_min_factor`, default 0, range 0 to 1): the cosine, linear, rex and restart schedules end at the Learning rate times this, not at 0. At 0.1 they end at a tenth of the rate.

**Restart cycles** (`lr_cycles`, default 1): for `cosine_restarts`, how many cosine falls the steps after the warm-up are split into. Each starts again at the full rate.

## Warm-up

**Warmup steps** (`warmup_steps`, default 50): steps the rate climbs from near 0 to its full value. Used only when the warm-up share is 0.

**Warm-up share** (`warmup_fraction`, default 0, range 0 to 0.5): above 0, the warm-up is this share of the Steps (0.05 of 2000 is 100 steps) and replaces Warmup steps.

## Where the schedule does not apply

The schedule and warm-up do nothing with the Automagic family or `prodigyplus`. They do act on Hull's step.
