---
id: race-relay
title: Race relay, seed racers and picking the leader
group: Train
families:
- all
settings:
- race_pick
- race_follow
- race_parallel
- seed
- lora_rank
replaces:
- Configuration race
dropped:
- item: '''Monitor''s race table'' and ''Monitor > Images'' wording'
  reason: classic tab names; described as the race table and probe images
summary: 'Relay drops nobody: after each round the others continue from the round''s winner. Seed racers use it to take the best of several seeds. You can pick each round''s leader yourself.'
---
Relay mode changes how a [configuration race](topic:configuration-race) ends rounds. Use it when you want the best of several seeds or configurations at every probe rather than separate runs.

## Relay

*Relay: everyone continues from the round's winner* drops nobody. After each round the others take over the winner's:

- LoRA,
- optimizer state,
- weight average,
- likeness history.

They train the next round with their own settings, seed, image order and noise.

Every racer trains all the steps (N racers, N runs' steps). The last round's winner is the run's LoRA. The others are saved as `_final` files, and `<job>_best` is the best any of them reached.

Rows may not change the LoRA's shape (rank, alpha, layers, adapter). Relay is not available with one configuration per GPU.

## Seed racers

*Add seed racers* (seeds such as `1-4`) adds one `seed=` row per seed and turns relay on. It gives the best of several seeds at every probe instead of separate runs. See [`seed`](setting:seed) and [Experiments](topic:experiments).

## Picking the leader yourself

*Pick the leader yourself after each round* works with relay only.

1. At the end of each round the run waits.
2. Look at the round's probe images. Each racer's carry its name.
3. Press *Continue from* on the racer everyone should go on from, in the race table.

In the last round your pick is the run's LoRA. With no pick within *Wait for the pick* minutes (0 = no limit), the highest likeness score leads as usual. A Stop while it waits does the same.

The GPUs sit idle while the run waits. A rented GPU bills for that time.
