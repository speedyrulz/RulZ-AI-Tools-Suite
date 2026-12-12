---
id: copy-check
title: Copy check (SSCD)
group: Train
families:
- all
settings:
- copy_check
- copy_max
replaces:
- Copy check (SSCD)
dropped:
- item: '''Train tab, Likeness probes & controller, Advanced, Likeness-filtered self-training'' placement'
  reason: classic layout only
summary: Compares rendered pictures with your training photos using SSCD, to catch a LoRA that redraws a photo. Self-training leaves out copies; probes only log the closest photo.
---
A LoRA trained on a few photos can learn to redraw one of them: same pose, same outfit, same background. The copy check measures how close a render comes to one of your photos. Turn it on for races and self-training.

## How it measures

SSCD is a copy detector. The score is a cosine: about 0 for an unrelated picture and above 0.9 for a flipped copy.

## Copy check

**Copy check (SSCD)** (`copy_check`, default `auto`):

- `auto`: on with self-training.
- `on`: for any run with probes as well. Turn it on for races: in one, the highest score was also the only run over the copy limit, memorising one photo.
- `off`.

## Copy limit

**Copy limit** (`copy_max`, default 0.5, range 0.05 to 1) is the SSCD cosine above which a picture counts as a copy of a photo. 0.5 is a likely partial copy in diffusion memorization studies. It is raised to the photos' own typical match among themselves + 0.1 when they already look alike, as in one shoot in one room.

## What it acts on

- Self-training leaves out a picture above the copy limit. The round's log and `selftrain.json` show it as "copies a photo".
- Each probe logs its closest training photo and score: "copy" in the probe line of the classic UI's Monitor, `copy` in `likeness.jsonl`. That decides nothing.
- Before training, unless Copy check is `off`, it also compares the photos with each other: see [Near-duplicate photos](topic:near-duplicate-photos).
- The Hull optimizer in a race needs the copy check `on`. See [Hull](topic:optimizers-hull).
