---
id: nora
title: NoRA
group: Train
families:
- all
settings:
- lora_init
replaces: []
dropped: []
summary: Normalises a LoRA's lora_down, once at the start or in every use while training. Needs a much lower learning rate. Measured on language models only and not yet measured here.
---
NoRA (Normalized Low-Rank Adaptation, arXiv 2608.31036) normalises a LoRA's `lora_down` so that each input column has length 1 over the rank. Its authors measured it on language models only. It is not yet measured in RulZ AI Trainer, so race it before relying on it.

## Setting

**LoRA start** (`lora_init`), two of its values:

- `nora_init` (NoRA init): `lora_down` is normalised once, right after the usual random start. From then on it is an ordinary LoRA.
- `nora` (NoRA): `lora_down` is normalised in every use while training. The saved file holds the normalised matrix, so it is a normal LoRA that loads anywhere.

## Learning rate

The normalised matrix is much larger than the usual random one, so the same learning rate changes the model far faster: about sqrt(3 x inputs / rank) times, roughly 34 times at rank 16 on a layer with 6,144 inputs. Start much lower: for a LoRA that trains at 1e-4, try 3e-6 to 1e-5, with alpha = rank. No learning rate is changed for you.

## Where it works

- A plain LoRA, with or without DoRA. Not the other adapter kinds and not a fine-tune.
- `nora` also does not work with the Keel optimizers or Hull, the Wan 2.2 A14B expert pair, `resume_from`, or weight noise in `absolute` mode. Continue a `nora` run from its training state (`resume_state`).

## Racing it

It can be set per row of a [Configuration race](topic:configuration-race): `lora_init=default`, `lora_init=nora_init` and `lora_init=nora` as three rows, each with its own learning rate. In a relay race every row is `nora` or none is. See [Adapters](topic:adapters).
