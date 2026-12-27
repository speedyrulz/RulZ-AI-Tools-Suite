---
id: lora-isolation
title: LoRA Isolation
group: Train
families:
- all
settings:
- isolation
- training_maps_images
replaces:
- LoRA Isolation
dropped:
- item: '''(Train tab)'' placement and ''Dataset rows'' wording'
  reason: classic layout only
- item: Setting key training_maps_images
  reason: matched by mistake from the pack
summary: LoRA Isolation keeps your subject off everyone else in a picture, after Fizgig's method. Training takes about 1.5 to 2 times as long.
---
*LoRA Isolation* ([`isolation`](setting:isolation)) keeps your subject or subjects off everyone else in a picture, after Fizgig's method. Use it when a character LoRA makes strangers in the picture look like the subject. Training takes about 1.5x to 2x as long.

## What it does

- Every caption that names a subject also trains without its trigger, held to the model without the LoRA (DOP). There `gweltman at a cafe` becomes `a man at a cafe`, and `gweltman, a young man walking` becomes `a young man walking`.
- The trigger is joined to its class word: `gwelt, a man` trains as `gweltman`. Prompt with that word. The sample and probe prompts are rewritten.
- Each person gets side-by-side pictures of one of their photos next to a generated stranger, captioned stranger first.
- Several subjects, one per dataset with its own *Trigger* on the dataset rows, balance.

## Is a and Kind

*Is a* on a dataset row sets what a subject is when its captions do not say. With one dataset, *Subject is a* and *Kind* beside the switch do the same where the row says nothing. *Kind* sets how it is trained:

- **person**: fused trigger and pairs;
- **animal or thing**: fused trigger;
- **style**: trigger kept, no pairs.

## Measured

Fizgig measured on Krea 2: strangers reading as the subject went from 48 of 50 to 0 of 50, with likeness unchanged.

See [Identity training](topic:identity-training).
