---
id: optimizers-automagic
title: Automagic 3 and Automagic 5
group: Train
families:
- all
settings:
- automagic_groups
- automagic_depth_rates
- automagic_momentum
- automagic_polarity_history
- automagic_min_lr
- automagic_max_lr
- automagic_lr_reset
- automagic_lr_reset_to
- automagic_taper
- automagic_taper_to
- automagic_clip_threshold
replaces:
- Optimizers
dropped:
- item: Automagic 4's settings, speed and measurements
  reason: Automagic 4 was removed in 4.159.0; Automagic 5 replaces it
summary: Automagic 3 and Automagic 5 tune the learning rate themselves. This page lists their settings and what is known about them.
---
`automagic3` and `automagic5` tune the learning rate themselves. The rate you set is only the start. Use them when you do not want to hunt for a learning rate. Neither has been measured on likeness here, so race them against `adamw8bit`.

A layer that gets its first gradient late, such as a sound layer when the first clips are silent, starts at the rate the others have reached, not at the rate you set.

## What does not apply

The learning-rate schedule, warm-up, LoRA+ and the per-image rate do not apply to the Automagic family. To lower the rate at the end of the run, use **Late taper** below.

## Automagic 5

Automagic 5 is ostris's version 5 (ai-toolkit, December 2026). ai-toolkit marks it experimental and under active development, so expect it to change there. RulZ AI Trainer has not raced it yet.

- **Its step** is Adafactor's, with each matrix's dominant gradient direction rotated out of the way first (a Householder reflection) and back after, so one strong direction cannot swamp the per-element scaling. Every tensor's step is then normalised to the same size.
- **Its rate** is one for every layer (or one per pool of layers, with **Separate rates by depth**). Each step it measures how well the raw gradient agrees with each weight's recent moves and nudges the rate up while they agree and down while they disagree.
- **Its state** is 1 byte per weight (the recent moves), plus the factored second moments.

It has no sign history and no trust-region clip, so **Polarity history** and **Clip threshold** do not apply to it.

It replaces Automagic 4, which RulZ AI Trainer removed in 4.159.0 after ostris took it out of ai-toolkit's UI as not working right. A config or a training state that names `automagic4` loads as `automagic5`.

## Automagic 3

Automagic 3's rate follows an extremes-only vote on each weight's recent update signs: only unanimous sign windows vote up and perfectly alternating ones vote down.

## Settings

**Automagic lr groups** (`automagic_groups`, default `single`): `single` gives every layer one learning rate. `by_type` gives text-side layers (Krea's text fusion), attention, feed-forward and the rest each their own rate, so a small, slower group is not outvoted by the large ones. Fizgig trains Krea 2 this way, with a polarity history of 16. With [Keel](topic:optimizers-keel), use one rate: the first Keel beat `by_type` by 4.4 body points over 8 seeds on one body-only set (p = 0.03). With **Separate rates by depth** on, Automagic 5 splits each group further.

**Separate rates by depth** (`automagic_depth_rates`, off since 4.170.0, Automagic 5, `keel5` and `keel5_fb` only): on, a LoRA gets two learning rates, one for the early and middle layers (0-88% of the depth) and one for the late ones. Off, every layer shares one rate, as with Automagic 3. ai-toolkit turned separate rates off because they could sink. Which is better has not been measured on a real model: race the two. A resume with the switch changed starts at the median of the saved rates.

**Momentum** (`automagic_momentum`, 0 = off, the default, Automagic 5 only): how much each step follows the updates before it. ai-toolkit uses 0.9.

- **What it does**: the step becomes an average of about the last 10 updates (at 0.9). The learning rate is judged against those 10 steps, not 64.
- **Is it better?** Not known. In two small synthetic tests it was better in one and worse in the other. It has not been tried on a real model here.
- **To find out**, race 0 against 0.9 at full length, with **Drop the lowest after each round** off: where it won, it was behind early on.
- **Keel ignores it**, because its gates need the longer history.

**Polarity history** (`automagic_polarity_history`, default 8, range 2 to 64, Automagic 3 only): how many steps of update signs the optimizer remembers.

**Min lr** (`automagic_min_lr`, default 2e-5) and **Max lr** (`automagic_max_lr`, default 1e-3) are the floor and ceiling of the self-tuned rate. The default floor, when it is not below the learning rate, drops to a fifth of the learning rate; a floor you set yourself always holds (the rate then starts on it). Before 3.24.0 the floor was 1e-8; the community saw the rate sink to 1e-5 and below and learning stop.

**Reset lr at Max lr** (`automagic_lr_reset`, off) and **Reset to** (`automagic_lr_reset_to`, 0 = the start rate): each time the rate reaches Max lr it drops back and the run goes on (with separate rates, each on its own). Not measured yet.

**Late taper** (`automagic_taper`, 0 = off, the default) and **Taper to** (`automagic_taper_to`, 0 = Min lr): over the last share of the run (0.25 = the last quarter of the steps) the rate falls smoothly from where it is to **Taper to**, so the weights settle. The optimizer can still go lower than the curve, not above it.

- **When it helps**: mostly with a high Min lr. With a floor of 1e-4 the rate cannot settle under 1e-4 by itself.
- **Below Min lr**: put a lower rate in **Taper to**, such as 1e-5. Min lr then comes down with the taper, and only there.
- **Give the run enough steps.** The taper takes learning away from the last ones. In a small synthetic test it ended level or about 1% better once learning had levelled off, and clearly behind while the run was still improving fast. It has not been tried on a real model.
- **Resume**: a run stopped inside the taper goes on from its rate. A finished run made longer adapts again until the new last share.
- A run that stops early never reaches the end of the taper.

It works with Keel too. To race it, turn **Drop the lowest after each round** off, so every configuration trains to its last step: one dropped before the taper begins is judged without it.

**Clip threshold** (`automagic_clip_threshold`, default 1.0, Automagic 3 only): how large an update may be before it is trimmed (the update trust region).

## Seeing the rates

When the optimizer runs more than one rate, Monitor's **Learning rate** tile names them (`layers 0-88% 2.3e-04 · 88-100% 1.1e-04`), the **Learning rate** chart draws a line for each, and the log writes them every 100 steps. With `by_type` groups the lines carry the groups' names; above 8 rates there is one line per group. The tile's main number is their average. With one rate the chart has the one line.
