---
id: training-maps
title: Training maps
group: Reference
families:
- all
settings:
- training_maps
- training_maps_every
- training_maps_images
- training_maps_trigger_off
- maps_async
replaces:
- Training maps
dropped:
- item: '''Train tab, Training maps section'' and ''Training maps tab'' placement'
  reason: classic layout only
summary: Heat maps drawn over a few training pictures that show what the LoRA has learned, what it has not, where it acts and where the trigger word acts. They only observe.
---
Training maps show, for a few of your pictures, where on the picture the LoRA is learning. Use them to see whether it acts on the person or on a recurring background or prop. They follow Fizgig's training maps and only observe: they change nothing in training.

## How they are captured

With **Training maps** (`training_maps`, off) on, a few training pictures are checked before training and about once an epoch, at three fixed noise levels with fixed noise. Only the LoRA changes between captures. A capture takes a few seconds. They are not available in a configuration race, nor on SDXL, LTX-2.3, LTX-2.5 or Wan 2.2 A14B.

- **Pictures** (`training_maps_images`, default 3, range 1 to 12): how many pictures to map. At least one per dataset.
- **Every N steps** (`training_maps_every`, default 0 = each epoch): steps between captures.
- **Trigger-off pass** (`training_maps_trigger_off`, off): also maps each picture with the trigger word taken out of its caption, to show where the LoRA changes the prediction although it was not asked for. The log gives one number per capture, the bleed: how much the LoRA acts without the trigger word against with it. Near 0 means tied to its trigger; near 1 means it acts the same either way. Costs two more forward passes per picture and noise level. On its first real run, with long captions that describe the person, it read 0.98 to 0.99 all run and told nothing.
- **Training maps on the second GPU** (`maps_async`, experimental): see [Probes on the second GPU](topic:probes-second-gpu).

## The four maps

Open them on a run's Training maps page. Each is drawn over the picture.

| Map | How to read it |
| --- | --- |
| **Learned since the start** | Green is better, magenta is worse. Read it first. |
| **Not learned yet** | Red is where the LoRA misses most. |
| **Where the LoRA acts** | Should sit on the subject. On a recurring background or prop, the LoRA learns that too. |
| **Trigger word** | Should sit on the subject, not on a logo, watermark or object. Coloured from the quietest area up. |

## Learned, measured as

This changes how the first map is scaled:

- the amount of error gone,
- a share of each part's own starting error, which shows how far along each part is whatever it started at,
- that share on one scale for every run (full colour = half gone), to compare two runs.
