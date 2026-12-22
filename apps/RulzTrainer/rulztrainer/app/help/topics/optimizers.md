---
id: optimizers
title: Optimizers
group: Train
families:
- all
settings:
- optimizer
- learning_rate
- adam_beta1
- adam_beta2
- adam_eps
- weight_decay
- max_grad_norm
- prodigyplus_args
replaces:
- Optimizers
dropped:
- item: Keys the pack attached to this section (lora_targets, isolation_pair_weight, reward_lr, experiment)
  reason: they are named only in passing, not explained here
- item: '''Train tab and Wizard'' wording for where adamw8bit is the starting choice'
  reason: classic layout only
summary: 'Which optimizer to pick, what each one does, and where the details of Automagic, Keel and Hull are. Race the optimizers: only a few have been measured for likeness.'
---
The optimizer decides how far each weight moves on every step. Pick it with **Optimizer** (`optimizer`). Use this page to choose; the self-tuning families have their own pages: [Automagic](topic:optimizers-automagic), [Keel](topic:optimizers-keel) and [Hull](topic:optimizers-hull).

## The choices

| Optimizer | What it is |
| --- | --- |
| `adamw8bit` | AdamW with 8-bit state. The starting choice on Train. |
| `adamw` | AdamW with full-precision state. A config that names no optimizer uses it. |
| `adafactor` | A smaller state. The fine-tune choice. |
| `came` | Adafactor-like, for LoRAs. Never run in a real training here. |
| `muon`, `normuon` | Orthogonalised momentum. See below. |
| `automagic3`, `automagic5` | Tune their own learning rate. `automagic5` is experimental (ai-toolkit too). |
| `keel5`, `keel5_fb`, `keel3`, `keel3_fb` | Automagic with extra machinery for a character's identity. |
| `hull` | Moves each layer by a share of its own weight. Experimental. |
| `prodigyplus` | Prodigy with Schedule-Free. Finds its own rate. |

The Guided path's Style goal picks `came` on the models it lists under its style and object goals. Which optimizer reaches likeness first is not measured for most of these: race them (see [Configuration race](topic:configuration-race)).

## AdamW and Adafactor

`adamw8bit` and `adamw` are the standard. The Adam settings apply to these two only:

- **Adam beta 1** (`adam_beta1`, 0.9), the momentum of the gradient average.
- **Adam beta 2** (`adam_beta2`, 0.99): RulZ's default. PyTorch's and OneTrainer's is 0.999, which forgets more slowly. Which is better here is not tested.
- **Adam epsilon** (`adam_eps`, 1e-8), added to the divisor so it never reaches 0.

**Weight decay** (`weight_decay`, 0.01) and **Max grad norm** (`max_grad_norm`, 1.0; 0 = off) are shared. Hull ignores both. A full fine-tune uses *Pull toward the original* instead of weight decay.

## Muon and NorMuon

`muon` steps each weight matrix as a whole. Its momentum is replaced by the nearest orthogonal matrix, so every direction of the update gets about the same step and fine detail does not wait behind the broad shapes.

- Its step size is matched to AdamW's, so AdamW's learning rates apply as they are (1e-4 for a LoRA).
- The schedule, warm-up, LoRA+ and the per-image rate work as with AdamW.
- State: one full-precision number per weight.
- Fizgig has trained every picture model's LoRAs on it since November 2026: level with AdamW on likeness in its test, sharper detail by eye. Measured here once (Qwen-Image 2.1, rank 32): level with `adamw8bit` on every likeness score at about twice the time a step.
- With **LoRA targets** (`lora_targets`) `embed`, `modulation` or `text_in` it warns: Muon's authors and OneTrainer keep those layers on AdamW.

`normuon` is Muon with each row's step evened out by a running mean of its size (NorMuon, OneTrainer's default Muon). It is experimental and has never run in a real training here. Race it before relying on it. It keeps one more number per row.

## Came

`came` keeps one full-precision number per weight plus small row and column statistics, about Muon's size. Its steps grow where the update holds steady, so they run larger than AdamW's at the same rate. Start near 5e-5, as Fizgig does. Fizgig compared it with Muon and Automagic 3, not with adamw8bit.

## Prodigy Plus

`prodigyplus` (Prodigy + Schedule-Free) has never run on a real model here. It finds its own learning rate, so the **Learning rate** box is a multiplier locked to 1.0. It averages its weights instead of following a schedule:

- Saves, samples and probes use that average.
- The weight average (EMA) and the gradient clip are off and locked. The schedule and warm-up do nothing.
- It cannot be raced, trained on a split model or used for a full fine-tune.
- It takes no LoRA+, per-image learning rate, likeness lr control, weight noise or reward stage.
- It keeps a full-precision copy of every weight, about 4.4 bytes a weight of optimizer state.

**Optimizer options (prodigyplus)** (`prodigyplus_args`) takes `key=value` words, with values as in Python (`True`, `1e-5`, `None`, `0.9,0.99`). The default is `d0=1e-5 use_orthograd=True eps=None`: Fizgig's recipe without bias correction. Add `use_bias_correction=True` for its warm-up, which on a run of a few hundred steps kept the rate at its start in Fizgig's test. Add `orthograd_per_row=True` to apply OrthoGrad to each row of a weight on its own rather than to the whole tensor: adv_optm's per-row mode, which its author suggests for OFT and embeddings (untested in RulZ on a real run). The Weight decay field sets `weight_decay`.

## Learning rate

**Learning rate** (`learning_rate`, default 1e-4) is how far each step moves the adapter. Automagic and Keel only start from it and tune their own. Hull uses its own **Hull step** instead. See [Training length and learning rate](topic:training-length) for the schedule, warm-up and alpha scaling.

## What has been measured

- Qwen-Image 2.1, rank 32 at 1e-4, one run each on one set of 62 photos: the first `keel` (on Automagic 4, since removed) led `adamw8bit` and `muon` by 12 to 15 combined points with the best FaceNet score, but had the highest copy score of the three (0.61). `muon` tied `adamw8bit` at about twice the time a step.
- Krea 2, two seeds on one small set at gradient accumulation 1: that `keel` showed a repeated face gain (FaceNet 52.7 and 54.3 against 44 to 49) and no repeated body gain. `keel_fb` tied it on one seed.
- `automagic5`, `keel5`, `keel5_fb`, `keel3` and `keel3_fb` have not been raced yet; `keel5` has trained real LoRAs. RulZ AI Trainer 4.159.0 removed `automagic4`, `keel` and `keel_fb`: a config naming one loads as `automagic5`, `keel5` or `keel5_fb`.
- Automagic was measured for learning rates and speed only, so `adamw8bit` stays the starting choice.
- `adafactor` is Fizgig's pick for a full fine-tune. It is not tested for LoRAs.

## Limits

- `keel5_fb`, `keel3_fb` and `hull` are refused on SDXL, LTX-2.3, LTX-2.5 and Wan 2.2 A14B. They read the face-token taps and region gains, which those models do not have.
- Wan 2.2 A14B: `adamw8bit` is the recommended optimizer. Automagic and Keel are allowed: each expert's adapter is in groups of its own, so their adapted rates stay apart. Their effect on likeness is unmeasured.
