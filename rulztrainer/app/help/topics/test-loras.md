---
id: test-loras
title: Test LoRAs
group: Compare
families:
- all
settings: []
replaces: []
dropped: []
summary: Render your LoRAs at several strengths on the same prompts, see which looks most like your subject, and which one the test suggests.
---
Test LoRAs answers "which of my LoRAs is best, and at what strength?". It renders each file on the same prompts and seeds at every strength you list, and scores every picture as the training probes are scored. Open it from Compare.

## What you choose

- The LoRA files: final, best and step saves of your runs. All of them must come from the same base model.
- Prompts, seeds and strengths.
- **Also render without the LoRA** (ticked for a new test): one more column with the base model alone, to compare against.

## What you get

A grid of pictures, a score table, the best strength of each LoRA and the winner. The winner is the highest likeness score.

The score does not see everything, so each column also shows:

- **Framing:** how many pictures kept the framing their prompt asks for (headshot, waist-up or full body). Prompts that name no framing are not counted.
- **Soft:** the pictures are much less crisp than in the other columns.
- **Copy:** a picture is very close to one of your training photos.

A measure that could not run says why. The copy check downloads about 99 MB the first time.

## Suggested

Under the winner, **Suggested** names the file and strength the test would take: the highest likeness among those that kept the framing, are not soft and copy nothing. When two are within 2 points it takes the lower strength. It says what it counted and what it did not check.

It is advice only. Its limits are not yet checked against many real tests, so look at the pictures before you decide. When no save looks more like your subject than the model without a LoRA, it says so.

Tests made by an older version open as before, without these measures.

See [Blind compare and your votes](topic:blind-compare) to judge two columns yourself.
