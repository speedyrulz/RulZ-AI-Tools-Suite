---
id: wizard
title: Guided setup (the Wizard)
group: Getting started
families:
- all
settings:
- trigger_word
- job_name
replaces:
- Wizard
dropped:
- item: Setting keys training_maps_images and experiment that the pack attached to this section
  reason: the section does not explain them
- item: '''The Wizard tab'' and ''seven short pages'' as the new UI''s layout'
  reason: these describe the classic Wizard; the new UI's Guided path is described only by what it asks
summary: Guided setup fills in the basics for a character, style or object LoRA. It edits the same settings as All settings, so you can switch at any time.
---
New to LoRA training? Use **Guided** on the Train page. It is the new UI's version of the classic Wizard. It sets up a character / person LoRA, or a style, or an object.

## What it asks

The classic Wizard has seven short pages, and Guided covers the same ground:

1. What you are training: the goal, the [Job name](setting:job_name), the [Trigger word](setting:trigger_word), and how much of a person counts.
2. The model.
3. Your photos.
4. The training.
5. Samples and likeness checks.
6. Extras.
7. Review and start.

The basics are filled in for you: the identity recipe with LoRA rank 32 and `adamw8bit` at 1e-4. Guided also offers recommendations for your model and photos. **Use** takes one; **Apply recommended** takes every one not in use yet, as one step you can undo. Guided shows the basics; every other setting is in **All settings**.

The Experimental extras section asks whether you want experimental settings. Each one has a **What is this?** button saying what it does and what testing found so far.

Guided and All settings edit the same settings, so you can switch between them at any time.

## Style and object goals (since 4.19.0)

The first page also asks what you are training. **Style** (an art or photo style that applies to anything) and **Object** (an animal, product or thing) skip the identity recipe and the likeness probes:

- No face or body references and no probe prompts.
- The probe-dependent extras (likeness boosters, the race) are left out.
- Sample pictures are on at every checkpoint instead.

There is no automatic likeness score. You pick the best checkpoint by eye: from the samples, in **Compare > Test LoRAs**, or with **Blind compare**.

Mirrored copies start on. Turn them off if the object is not symmetric (text, a logo).

### Optimizer picks for a Style

For a Style, Guided picks `came` at a fixed 5e-5 on MOSS-Image, Anima, Qwen-Image 2.1, FLUX 3 Klein, Krea 2, Z-Image Turbo, SDXL and MiniMax H3 (image and video), as Fizgig's Style presets do. Z-Image Base keeps `muon` at 1.5e-4. The other models keep `adamw8bit`.

Fizgig compared `came` with Muon and Automagic v3 on an 8-picture papercut set, not with `adamw8bit`. `came` has not run on a real model in RulZ AI Trainer yet.

See also [Quick start](topic:quick-start) and [Identity training](topic:identity-training).
