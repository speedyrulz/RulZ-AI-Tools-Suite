---
id: blind-compare
title: Blind compare and your votes
group: Compare
families:
- all
settings: []
replaces:
- Previous runs (run history)
dropped:
- item: '''On the Test LoRAs tab'' wording'
  reason: described as Compare > Test LoRAs
summary: Vote on which of two unlabelled probe pictures looks better, then see how often each automatic score agreed with you. Since 4.17.0.
---
Which setup looks better is your call. Blind compare lets you vote without knowing which picture belongs to which run. Since 4.17.0.

## A round

1. Tick one or two runs and press **Blind compare**.
2. Pick a step for each run (default: its best step), or two steps of one run.
3. You see the kept probe images of the same kind and seed side by side as X and Y, in a random order, with no names.
4. Press **X is better**, **Y is better** or **Same** (keys 1, 2, 3). The names show for a moment, then the next pair comes.

**Skip** leaves a pair unvoted. **Stop** ends the round. **Show names** turns blinding off for a round: those votes are saved but not counted.

In Compare > Test LoRAs, **Blind compare** does the same with two columns (a LoRA at a strength) of a test.

## Your votes

**Your votes** tallies wins, losses and ties per run and step (or per test column) from your blind votes, using the latest vote on each comparison. It also says how often each automatic score (face, body, gold, combined) picked the same winner as you, so you can see whether to trust a score.

Votes are kept in `_votes.json` in the history folder. **Forget all votes** deletes them.

See [Comparing probe images](topic:run-probe-images) for the images, and [Experiments](topic:experiments) for numbers over several seeds.
