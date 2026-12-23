---
id: training-resolutions
title: Training resolutions and step-up
group: Train
families:
- all
settings:
- resolutions
- resolution_step_up
- step_up_patience
- step_up_stop_patience
- step_up_holdout
replaces:
- Training resolutions
dropped:
- item: Where the resolution controls sit in the classic Train tab ('next to the resolutions')
  reason: classic layout only
summary: Train at one or more picture sizes, mixed in every epoch or lowest first with Resolution step-up, which moves up when the likeness score stops improving.
---
Training resolutions set the picture size the model learns at. Use several to train more than one size in one run. Use Resolution step-up to start small and move up only when the likeness score stops improving.

## Picking sizes

**Training resolutions** (`resolutions`) takes one or more megapixel values. 1 MP is 1024x1024 pixels. Each image is bucketed to every selected area with its aspect ratio kept. Latents (the images in the model's compressed form) are cached once per resolution.

If you pick several values and leave Resolution step-up off, all of them are mixed in every epoch.

## Resolution step-up

**Resolution step-up** (`resolution_step_up`, experimental) trains the lowest selected resolution first. It uses the probe likeness score to decide when to move on:

- When the score stops improving for *N probes*, the next resolution starts. *N* is **Probes w/o improvement before next resolution** (`step_up_patience`, default 1).
- At the highest resolution, *N probes* without improvement end training and save the final LoRA. *N* is **Probes w/o improvement at the highest before stopping** (`step_up_stop_patience`, default 1).

These are two separate counts. Step-up replaces the early-stop patience of the likeness probes.

## Step up on the held-out photos

**Step up on the held-out photos** (`step_up_holdout`, off) uses the held-out photos' subject score instead of the probe likeness score for both decisions: what the model learns of the subject on photos it never trained on.

- The two counts above then count held-out sweeps, not probes. A sweep runs once an epoch unless **Region sweep every** says otherwise.
- A rise must be more than half a point to count. Each stage starts its own count with its first sweep.
- The sweeps read every picture at the highest selected resolution for the whole run, so one score runs through every stage. A sweep costs what it would in a run at that resolution.
- **Stop after N sweeps without a better score** is replaced by the count at the highest resolution.
- It needs **Hold out N photos** or **Or hold out N% of photos**, and the likeness probes: if the sweeps cannot start or fail, the probes decide again and the log says so.
- Not with **Step up resolution at each pull**, and not for LTX-2.3, LTX-2.5, Wan 2.2 A14B or Ostris MGIT.

No run on a real GPU has tried it yet.

## What you need

- Likeness probes with face or body references, probing every N steps. Step-up does not work without them, with or without Step up on the held-out photos.
- Two or more resolutions selected to step up. With one, the trainer warns there is nothing to step up to, and the stop behavior still applies.
- It is not available in a race. See [Configuration race](topic:configuration-race).

## What testing found

The result is not settled. One run on one small Krea 2 set stalled at 0.25 MP until step 1600, so most of it was a plain run. Nothing clearly moved after 0.5 MP began, and steps took twice as long.

See also [Likeness probes](topic:likeness-probes), [Resolution step-up](setting:resolution_step_up).
