---
id: score-sample-folders
title: Score sample folders from any trainer
group: Compare
families:
- all
settings: []
replaces:
- Previous runs (run history)
dropped: []
summary: Compares finished runs from any trainer (ai-toolkit, Fizgig, OneTrainer, this one) on the likeness scores of their sample pictures, in one spreadsheet.
---
*Score sample folders* compares finished runs from any trainer on the likeness scores of their sample pictures, in one spreadsheet. Use it to put a run made elsewhere next to this trainer's runs.

## What you give it

List each run as `name = folder`: the folder holds its sample pictures, sub-folders included.

- A file or folder name with "face" marks face pictures. One with "body" marks body pictures.
- The step comes from the file name ("step000200", "200.png").
- The **baseline folder** holds the base model's renders of the same prompts without a LoRA. It is the zero of the face score and of the anchored body score. Use 4 to 8 body seeds.

## What you get

A spreadsheet, also saved in `output/_compare/`, with:

- each run's late checkpoints and its best one;
- charts;
- every raw score;
- the scale as formulas you can edit.

For how face and body scores are made, see [Identity probe scores](topic:identity-probe-scores).
