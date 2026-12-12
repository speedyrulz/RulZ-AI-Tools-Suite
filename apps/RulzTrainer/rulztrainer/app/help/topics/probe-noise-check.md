---
id: probe-noise-check
title: Probe noise check and fair race drops
group: Train
families:
- all
settings:
- noise_files
- noise_seeds
- race_drop_confidence
- race_drop_margin
- race_max_close_rounds
- probe_seeds
- likeness_noise_band
replaces:
- Probe noise and fair race drops
dropped:
- item: '''Train tab'' and ''Configuration race'' placement of the controls'
  reason: classic layout only
summary: A probe's score is partly luck of the seeds. The noise check measures how much, and the paired race drop uses that to drop a racer only when it is really behind.
---
A probe renders a few seeds and averages them, so part of every score is the seeds' luck. The probe noise check measures that luck for your probe settings. Use it before you trust a small gap between two checkpoints or two racers.

## Probe noise check

Give the **Probe noise check** two finished LoRAs of one run: a middle checkpoint and the best. Switch it on and press Start. It trains nothing. It renders the base model (the zero of the scale) and both LoRAs on many seeds, the same ones for each, with face and body as two renders per seed.

It writes `noise/noise.json` with:

- how far one seed strays,
- how many probe seeds it takes to tell a 3, 5 or 8 point gap apart,
- a noise band that fits your probe settings.

Settings:

- **LoRA files** (`noise_files`): one per line. Two from one run is best.
- **Seeds per file** (`noise_seeds`, default 16, range 3 to 64).

The check uses the gold face scorer when it is set to auto. See [Gold face scorer](topic:gold-face-scorer). It is not available for Wan 2.2 A14B, whose pair saves one LoRA per expert.

Related probe settings: **Seeds per probe** (`probe_seeds`, default 1, up to 8; use 8 for a race) and **Noise band** (`likeness_noise_band`, default 1.0 point), the points a score change must exceed to count as a new best. Even with 8 seeds, gaps of about 3 body points did not hold up across seeds on a varied probe, and single runs differed by up to about 15 points. Repeat a close race with a second training seed.

## Fair race drops

In a [Configuration race](topic:configuration-race), a round may drop the racer with the lowest smoothed likeness score. Three settings keep that fair:

- **Smallest gap to drop** (`race_drop_margin`, default 7.5 points; 0 = any gap): the lowest leaves only when its smoothed score is at least this many points below the leader's. Identical settings trained twice were up to 7 points apart mid-run in a test race, so a smaller gap can be noise. Closer rounds drop nobody until the close-call limit.
- **Drop only when the probe seeds agree** (on when `race_drop_confidence` is above 0), with **Confidence** (`race_drop_confidence`, 0.9 is a good start; range 0.5 to 0.99). The racers are probed on the same seeds, so each seed compares them like for like. The lowest also needs a paired test over its seeds (and those of the rounds since the last drop) to put it below the round's leader with that confidence. It checks that the seeds agree on the gap. The seeds cannot see training noise, which the gap covers. A round too close to call drops nobody. Use 2 or more probe seeds.
- **Close calls before it leaves anyway** (`race_max_close_rounds`, default 3): the race keeps everyone at most this many rounds in a row. The lowest then leaves anyway once it has trained all the steps.
