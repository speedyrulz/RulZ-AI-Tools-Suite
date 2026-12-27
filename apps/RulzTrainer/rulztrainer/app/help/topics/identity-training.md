---
id: identity-training
title: Identity training (character LoRAs)
group: Train
families:
- all
settings:
- preset
- trigger_word
- caption_dropout
- caption_dropout_keep_trigger
- reg_weight
- crop_augment
- network_type
- lokr_factor
- isolation
- region_weights
- lora_plus_ratio
- lora_init
replaces:
- Identity training (character LoRAs)
dropped:
- item: '''top of the Train tab, or Character / person in the Wizard'' placement'
  reason: the new UI has Identity training as a preset on Train and a Character / person path in Guided; the topic names them without a place
- item: Setting keys selftrain_weight and probe_floor_seeds attached by the pack
  reason: not named in the text
summary: The Identity training preset applies the measured recipe for a person or character in one go. This topic has the focus table, the recipe and its measured results, and LoKr.
---
The **Identity training preset** applies the measured recipe below in one go. It restores your previous settings when switched off. The command-line equivalent is `--preset identity`. In Guided, *Character / person* does the same and asks how much of the person the likeness covers. Use it for a LoRA of a person or character.

How the likeness is scored is in [Identity probe scores](topic:identity-probe-scores). Keeping the person off other people in a picture is [LoRA Isolation](topic:lora-isolation).

## Focus

*Character / person* asks how much of the person the likeness covers. It sets the loss weights (face region / person region), the score weights, the crops and the probes.

| Focus | Loss face / person | Score face / body | Crops | Probes |
|---|---|---|---|---|
| Face only | 3 / 1 | 100% / 0 | face | face only (no body references) |
| Face focus (the recipe) | 3 / 1.5 | 70% / 30% | face + bust | both |
| Face and body | 1.5 / 1.5 | 50% / 50% | face + bust | both |
| Body focus | 1.5 / 3 | 30% / 70% | face + bust | both |
| Body only | 1 / 3 | 0 / 100% | none | body only (no face references) |

The curriculum is on for the three in the middle. Guided also recommends the adapter (OFT for a character on Krea 2, LoKr at factor 4 for a character on Ideogram 4, else a LoRA), block swap for a card the model does not fit, LoRA Isolation, the look warm-up and how many checkpoints to keep.

## The recipe and what was measured

Measured on a small test set (120 steps, same seeds):

- Region-weighted loss gave the best face likeness (+2 points over baseline).
- LoRA+ at ratio 4 gave a small gain. Ratio 16 on a 2e-4 learning rate was unstable.
- `identity` timesteps were neutral.
- Auto crops *hurt* when the crops had to be upscaled.

Suggested recipe:

- *Region-weighted loss* on (face 3 / person 1.5 / background 0.3).
- **LoRA+ ratio** ([`lora_plus_ratio`](setting:lora_plus_ratio)) 4 with `adamw8bit`.
- *Auto crops* only when your photos are high-resolution. Crops are never upscaled by default.
- Timesteps left at `logit_normal`.

Rules of thumb for LoRAs:

- A LoRA's learning rate is about 10x a full fine-tune's and nearly independent of rank.
- Keep MLP layers in the targets.
- Small batches with more steps beat large batches.

## Caption dropout and the trigger word

*Dropped captions keep the trigger word* ([`caption_dropout_keep_trigger`](setting:caption_dropout_keep_trigger), Dataset section, default on): caption dropout trains on the trigger alone instead of the empty prompt, so the trigger by itself summons the subject. It is the picture's own trigger: its dataset's, else the run's, and the joined word with [LoRA Isolation](topic:lora-isolation).

## LoKr for identity

**LoKr** (the **Adapter** setting, [`network_type`](setting:network_type)) gives each layer a Kronecker pair instead of a rank-r pair: a small w1 (up to factor x factor) and a w2 holding the rest. The update tiles the weight with structure rather than a thin slice.

- Fizgig's measured default is **LoKr factor** ([`lokr_factor`](setting:lokr_factor)) 8: its highest likeness and more natural skin on the same data. Steps are about 20% slower. A 12B model's file is about 400 MB.
- Rank, alpha and LoRA+ do not apply.
- The file is LyCORIS format. ComfyUI's LoRA loader takes it for MOSS-Image and Krea 2. diffusers cannot load LoKr.
- A [race](topic:configuration-race) can pit LoRA against LoKr: put `network_type=lokr, lokr_factor=8` in one row.

See [Adapters](topic:adapters) for the other adapter kinds.
