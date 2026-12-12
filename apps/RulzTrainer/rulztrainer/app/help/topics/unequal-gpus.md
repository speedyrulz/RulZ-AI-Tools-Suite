---
id: unequal-gpus
title: Unequal GPUs (data parallel balance)
group: Train
families:
- all
settings:
- dp_balance
replaces:
- Unequal GPUs
dropped:
- item: Setting key reward_group that the pack attached to this section
  reason: it is an unrelated reward-stage setting, not part of this section
- item: '''Model, next to the GPU settings'' placement'
  reason: classic layout only
summary: With data parallel on GPUs of different speed, Data parallel balance splits each step by speed so the fast GPU does not sit idle.
---
In data parallel, every step waits for the slowest GPU. Data parallel balance (`dp_balance`) can reduce that waiting when your GPUs differ in speed. It only matters with data parallel on two or more GPUs.

## The three modes

**Data parallel balance** (`dp_balance`) has three choices:

- **auto** (default) times each GPU during the first steps. It splits a step's images by speed when that is at least 5% faster per image. The images per step stay the same.
- **grow** lets the faster GPU train more images in the slower one's time, so each step holds more images. Lower the steps to match.
- **off** keeps lockstep: no balancing.

The log says what was measured and chosen.

## Example

With the native FP4 compute mode (`nvfp4_matmul`), an RTX 50 card runs nvfp4 on FP4 tensor cores, and an RTX 40 card dequantizes, so the two are unequal. Two examples:

- auto, on two cards with gradient accumulation 4, splits the step 5+3 instead of 4+4.
- grow, on Krea 2 nvfp4, runs 3+2 batches instead of 1+1.

## Limits

Splitting a step requires several batches per step (gradient accumulation above 1).

See also [One configuration per GPU](setting:race_parallel), [Data parallel balance](setting:dp_balance).
