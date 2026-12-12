---
id: configuration-race
title: Configuration race
group: Train
families:
- all
settings:
- race
- race_patience_drop
- race_patience_rising
- race_follow
- race_pick
- race_parallel
- seed
- lora_rank
- lora_targets
replaces:
- Configuration race
dropped:
- item: '''(Train tab, after the likeness probes)'' placement'
  reason: classic layout only
- item: '''The Monitor tab shows'' / ''Monitor > Images'''
  reason: classic tab names; described as the run's race table and probe images
- item: Setting keys learning_rate, optimizer and timestep_sampling attached by the pack
  reason: they appear only as row examples
summary: A race trains several configurations in turn on the same photos and drops the one with the lowest smoothed likeness after each round. The last one standing trains to the end.
---
A configuration race trains several versions of the setup in turn, each until its next likeness probe, then the next one. Use it to choose between settings in one run instead of several. It needs likeness probes. Relay mode, seed racers and picking the leader yourself are in [Race relay](topic:race-relay).

## How a race runs

- After a round (every configuration probed once more), the one with the lowest smoothed likeness score is dropped. No one is dropped during the *Warm-up probe rounds*.
- The last one trains until *Steps*, counted in its own steps. The race therefore adds the others' steps; the section shows the total.
- Each row names a configuration and the settings it changes, for example `learning_rate=2e-4, lora_rank=32` or `lora_targets=[q, k, v, o], timestep_sampling=identity`. The rest of the setup is shared.
- All configurations start from the same LoRA initialisation and see the same images and noise, unless a row sets `seed=` (see [`seed`](setting:seed)).
- Training states are only saved after the race.

## Files

- While the race runs, a configuration's files carry its name: `<job>_<name>_<step>` and `<job>_<name>_best`.
- A dropped configuration is saved as `<job>_<name>_dropped`.
- The winner continues with the run's own names. `<job>_winner.yaml` holds its settings.

## Several GPUs

With data parallel on 2 or more GPUs, *One configuration per GPU at the same time* trains the configurations side by side. An odd one left over splits over the GPUs, or runs on the first.

## Dropping by hand

The race table shows each configuration's score per round. A *Drop* button on each one still in stops that configuration after the current step and saves its LoRA as `_dropped`. The race goes on without it. When one is left, it wins.

## Dropping by patience

- *Drop each one when it stops improving* drops a configuration once its own probes have not improved for *Probes without improvement* in a row, whatever the others score.
- *Keep one whose likeness is rising again* gives a configuration a chance after a dip. Out of patience, it stays as long as each probe's smoothed likeness is higher than its previous probe's, and leaves at the first one that is not. Beating its best resets the count. The race table and the log show who stayed.

## Limits

- Training states are not saved during a race.
- A race needs *EVA rho* at 1 when the LoRA start is EVA (see [`eva_rho`](setting:eva_rho)).

Related: [Experiments](topic:experiments) (repeat one configuration over seeds), [Likeness probes](topic:likeness-probes).
