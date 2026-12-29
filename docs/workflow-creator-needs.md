# What the Workflow Creator needs

Written 2026-12-29, at the end of the workflow pilot (`workflow-pilot-plan.md`). The pilot runs one fixed workflow: collect,
prepare, caption, check, train, test. The Workflow Creator would let you build your own from any RulZ app. This list says what is
there already, what is missing, and in which order it makes sense. It is a list, not a plan: nothing here is decided or started.

## What can be kept

- **The runner.** It works through the list of steps in a run's `workflow.json`: up to 50, in any order that has each input before
  its use, also the same kind twice. Pause, stop, resume, corrections and the check of every step before the start are not tied to
  the six steps.
- **The way apps take part.** An app is started as `python -m <app>.jobs` with `check`, `run` and `options`, and answers in lines
  the runner understands (`job-contract.md`). A new app needs those three commands, not a new way to talk.
- **The money rules.** One typed limit covers every machine of a workflow at its most expensive, and every machine is accounted
  for until it is gone.
- **The window's parts**: the step cards, reviews, run page, machine panels and approval.

## What is missing

In a sensible order. Each one is useful for the next.

### 1. Steps that describe themselves

The launcher has a fixed list of step kinds (`KINDS` in `src/shared/flow/contract.ts`), with the settings and result of each written
out there. A new kind needs a new launcher. `options` gives only lists of saved choices, such as prompts and training configs.

Needed: each app says, for each of its steps, its name and icon, what it takes, what it gives, and its settings (name, type,
limits, default, help). The window can then draw the form, and a new step needs only an update of its app.

### 2. Named kinds of files between steps

A step reads the result of one earlier step. What goes between them is always a list of files with their hashes, but the rules
behind it are about pictures, captions, LoRAs and test pictures.

Needed: named kinds (pictures, pictures with captions, video clips, music, text, a LoRA, a model, scores), so the Creator can refuse
two steps that do not fit. And steps with more than one input, such as a LoRA and a set of reference photos.

### 3. A new version of the workflow file

`workflow.json` is version 1, and only version 1 is read. Points 1 and 2 change it.

Needed: version 2, with version 1 still read, so old runs stay visible and one that waits can be resumed. Decide this before
anything saves version 2.

### 4. A window that does not know the steps

These parts are written for the fixed workflow:

- `flow/workflow.ts` and `screens/SetUp.tsx`: the steps, their order and their forms.
- `flow/model.ts`, `screens/Runs.tsx`, `screens/Review.tsx`: names, icons, and which review shows what.
- `screens/Result.tsx`, `screens/RunPage.tsx`: look for the steps called `train`, `test` and `collect`.
- `screens/Approve.tsx`, `flow/rent.ts`, `screens/Machines.tsx`: one machine for captions, one for training and its test.
- `src/main/flowService.ts`, `flowFiles.ts`, `flowNotices.ts`: folders, captions and notices of these steps.

Needed: each of them works from what the step says about itself. This is the largest part.

### 5. Saved workflows

A workflow exists only as a run. **Use these settings again** copies the settings of a run into the fixed set-up.

Needed: workflows with a name that are kept apart from their runs, can be changed, copied, exported and imported. An imported one is
somebody else's file: it must never bring a spending limit, a folder of this PC or a sign-in with it.

### 6. The visual editor

Only now, on top of 1 to 5: place steps, connect them, see at once what does not fit. A plain list of steps with **Add a step** is
most of the use for much less work, and could come first.

### 7. Choices, repeats and steps side by side

The runner always takes the first step that is not finished, and keeps one current step and one running command.

- **Choices** ("retrain when the score is under 60"): a step that decides, and steps that count as skipped.
- **Repeats** ("try three learning rates"): the same step several times, each with its own folder, and a limit on how often. With
  rentals, each round costs money, so the limit has to cover all rounds.
- **Side by side**: several commands at once, each found again after a restart, and one owner for each graphics card.

Choices are the smallest of the three, side by side by far the largest.

### 8. Rentals for any step

Only caption, train and test can use a rented machine, and only a test can use the machine of the step before it, directly after it.

Needed: any step may say what machine it needs, and steps next to each other may share one. The rule that nothing waits for you while
a machine costs money must stay. This part can lose money, so it needs the same care and tests as stage 5.

### 9. More apps

Four of the 22 apps in the launcher can be a step today:

| App | Steps |
| --- | --- |
| RulZ Image Crawler | Collect |
| RulZ Image Preparer | Prepare |
| Rulz Training Captioner | Caption |
| RulZ AI Trainer | Check, train, test |

The other 18 have no such command. By use, these would add the most:

- **RulZ Render**: make pictures or video as a step, also to fill a dataset.
- **RulZ Simple Video Clip Extractor**: the first step of a video LoRA.
- **RulZ Model Merger** and **RulZ Model Quantization Optimizer**: what comes after a training.
- **RulZ Music Trainer** and **RulZ LLM Trainer**: the same workflow for music and text.
- **RulZ Huggingface Manager**: upload a result. Publishing needs its own question each time.

## Before starting

Still to settle in the pilot itself, because the Creator builds on it: one whole run with both vast.ai machines, and the other cases
listed as not tried in the wiki page **Workflows**.

Questions for the owner:

1. A list of steps first, or the visual editor at once?
2. Which app should be the first new step?
3. Are workflows shared with other people, or only kept on this PC?
