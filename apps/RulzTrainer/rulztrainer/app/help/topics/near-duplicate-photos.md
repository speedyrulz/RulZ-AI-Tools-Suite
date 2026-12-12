---
id: near-duplicate-photos
title: Near-duplicate photos
group: Train
families:
- all
settings:
- copy_check
- copy_max
replaces:
- Near-duplicate photos
dropped: []
summary: Before training, the copy detector compares your photos with each other and names any pair that matches above the copy limit. It only warns.
---
Two photos that are nearly the same picture are trained about twice as often as one photo, and they are the likeliest to be memorised. The near-duplicate check finds such pairs before training. Use its list to decide which photo to remove.

## What it does

Before training, unless **Copy check** (`copy_check`) is off, SSCD compares your training photos with each other. SSCD is a copy detector of about 99 MB, downloaded once. It names any two photos that match above **Copy limit** (`copy_max`, default 0.5).

The run's page in Runs shows the pairs and the log lists them.

## What to do

The check only warns. To act on it, remove one photo of each pair and start again.

See [Copy check](topic:copy-check) for the copy limit, the probe copy score and the modes.
