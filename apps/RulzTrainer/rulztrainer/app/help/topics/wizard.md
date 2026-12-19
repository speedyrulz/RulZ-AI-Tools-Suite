---
id: wizard
title: Guided setup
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

Guided is one page with a path of steps across the top and the **Your run** ticket beside it. The path covers the same ground as the classic Wizard's seven short pages:

1. **What**: what you are training (the goal) and, for a person, what the likeness should cover. The [Job name](setting:job_name) is at the top of the ticket.
2. **Model**: the model to train on.
3. **Dataset**: your photos and the [Trigger word](setting:trigger_word). Tick one or more datasets. With none on this PC yet, the step says how to add a folder or make one on the Datasets page.
4. **Training**: how long the run is and how fast it learns.
5. **Adapter**: the size of the LoRA (its rank).
6. **Likeness**: how often the run checks the likeness. The reference pictures it checks against are in **All settings**, under Likeness.
7. **Saving**: how often the run saves a checkpoint and makes sample pictures, and the prompts for them.
8. **Extras**: the experimental settings, if you want any.

The path ends in a **Start** flag. A step that needs you carries an amber mark, on the path and in the ticket. While something holds the run back, the ticket says what in one line and gives a link to the place that puts it right: with no dataset ticked it reads "No dataset picked yet. Add or tick one under Dataset." and **Go to Dataset** takes you to step 3. A link to a setting Guided does not show, such as the reference pictures, opens it in All settings. The words of the check itself are folded under the line, under **What the check said**. When nothing holds the run, the ticket reads **Ready to start** and **Start** turns on.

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

### What the community found for styles and objects (since 4.146.0)

Some style and object values follow runs that people trained and showed results for in the training community's Discord channels (banodoco, AI Toolkit and OneTrainer). None of them is measured in RulZ AI Trainer, and each reason says where it comes from.

- **A style's steps stay where people kept their style checkpoints:** Krea 2 1000-1500, MOSS-Image 1000-2000, FIBO 2 400-800, Ideogram 4 1000-3000, Z-Image Turbo 1000-2500, Z-Image Base 2000-6000, LTX 4000-10000. Other models keep the usual 1000-4000.
- **Ideogram 4** starts a style and an object at 5e-5.
- A **Z-Image Base** style and an **LTX-2.3** style train at rank 64.
- On **MOSS-Image**, train on Base, not SFT. On **MiniMax H3**, a style trained on pictures alone loses its motion.
- For an **object**, the reason under Steps says what the community found on that model. Often it found that objects were hard: nobody posted a trained object recipe for any model.

Pick the best checkpoint from the samples either way.

### What the community found for characters (since 4.147.0)

The character set-up was checked against the same logs. Most defaults held up; nothing there contradicted a value RulZ AI Trainer or Fizgig measured. What changed or was added:

- **Ideogram 4.6** trains a character at rank 128 with plain AdamW at 1e-5 and 1024 px, for 4000 to 7000 steps. AdamW8bit at 1e-4 burnt the character quickly.
- **Z-Image Base** trains a character at 2e-4, the top of Fizgig's range. At least eight trainers found 1e-4 never locked a face on.
- On **MiniMax H3**, Ref2VA learned a face far better than FL2VA. Photos teach the face and video clips the voice.
- **FLUX 3 Klein** learned identity less well than FLUX.2 Klein at the same settings.
- OFT on **Krea 2** was trained and used on Raw: one trainer found it breaks Krea 2 Turbo.

See also [Quick start](topic:quick-start) and [Identity training](topic:identity-training).
