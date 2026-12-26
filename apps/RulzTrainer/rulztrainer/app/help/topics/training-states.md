---
id: training-states
title: Training states and out-of-memory retries
group: Train
families:
- all
settings:
- save_state
- resume_state
- oom_retries
replaces:
- Training states
dropped:
- item: '''LoRA, Advanced'' placement of Save training state'
  reason: classic layout only
- item: Setting keys gradient_checkpointing, batch_size and optimizer that the pack attached to this section
  reason: they appear only as names of what a retry changes or never changes, not as settings explained here
summary: A training state lets a stopped run continue exactly where it stopped. Out-of-memory retries restart a run that ran out of memory on lighter settings.
---
A training state is a snapshot you can resume from. Out-of-memory retries use the newest state to restart a run that ran out of memory. Use them to continue a stopped run or to leave long runs unattended.

## Training states

**Save training state** (`save_state`, on by default) writes `state_XXXXXX/` folders next to the saved LoRA. Each folder holds:

- the LoRA in fp32
- the optimizer
- the scheduler
- the random number state (RNG)
- the likeness controller

Point **Resume from training state folder** (`resume_state`) at one of these folders to continue where the run stopped. It keeps the best score, the patience count and the likeness scale it had.

A run that fails on an error saves its LoRA and a state first. A failed sample or probe is logged and training goes on.

## Out-of-memory retries

**Out-of-memory retries** (`oom_retries`, default 3, 0 = off) restart a run that ended because GPU or system memory ran out. The restart happens by itself, before the next queued run.

Each retry goes in order:

1. It continues from the newest training state on the same settings.
2. If it runs out again at about the same point, it goes one step lighter: gradient checkpointing on first, then no blocks keeping their activations, then more block swap. When locking system RAM failed and activation offloading is on, it turns that off first.

Batch size, resolution and precision are never changed. When nothing lighter is left, the log says what to change.

The failed try's logs are kept as `train_oom1.log` and `console_oom1.log`.

See also [Block swap](topic:block-swap), [Save training state](setting:save_state).
