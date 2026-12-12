---
id: experiments
title: Experiments with several seeds
group: Compare
families:
- all
settings:
- experiment
- experiment_arm
- seed
replaces:
- Previous runs (run history)
dropped:
- item: '''Experiments section, above Saved files'' and ''Advanced > Experiment on the Train tab'' placement'
  reason: classic layout only
summary: An experiment repeats each configuration with several seeds and gives each arm a mean, spread and 95% interval, then a verdict against a baseline arm. Since 4.16.0.
---
An experiment repeats each configuration (an **arm**) with several training seeds. Runs of the same settings differ by several points, so one run cannot tell a better setting from luck. Use an experiment when two settings score close together. Since 4.16.0.

## Making one

- **From finished runs.** Tick runs and use [Queue again](topic:run-again-settings-diff) with **Seeds** such as `1-4` and an **Experiment name**. Every ticked run becomes one arm, with one run per seed. An arm keeps the run's own arm name if it has one, otherwise the run's label cut to 40 characters.
- **From the setup.** Set **Experiment** ([`experiment`](setting:experiment)) and **Arm** ([`experiment_arm`](setting:experiment_arm)) on the Train page (the same arm for repeats, a different **Seed** ([`seed`](setting:seed)) for each run).

Both only tag the runs. Training is unchanged.

## Reading the result

Experiments are listed newest first. For each one, pick:

- the metric: combined, face, body or gold;
- which probes count: the second half of each run, or from a step you give;
- how they become one score per run: mean, best or final;
- the baseline arm.

Your choices are kept per experiment.

The table gives each arm's runs, mean, spread (sd) and 95% interval, the copy-limit breaches, how much of the framing was kept, where the score came from, and its runs. Under it, each arm gets a verdict against the baseline: whether the gap is settled or inside the noise, and how many runs per arm would settle it.

The run, not the probe seed, is the unit. The probes of one run share its LoRA, so more probes do not make an arm more certain. More runs do.

**Runs with the same settings in your history** pools every saved run that has the baseline's exact settings, tagged or not. A single new run can then be read against the spread you have already seen.

The chart shows every run as a dot, each arm's mean as a diamond and its interval as a line.

See also [Configuration race](topic:configuration-race) for several configurations in one run.
