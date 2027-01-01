# Workflow pilot: plan

Written 2026-12-20. Status: every stage is built and released; stage 6 came with launcher 1.65.0, where **Workflows** is
on for everyone. What comes next is in `workflow-creator-needs.md`. How it went: stage 0 is done, the owner approved the
drawings on the same day.

Stage 1, the runner, is built (launcher 1.51.0) and described in `workflow-runner.md`. Stage 2, the apps' step commands,
is built (launcher 1.52.0) and described in `workflow-steps.md`; they have run through the runner with pretend models
only, no real model, GPU or rental yet.

Stage 3, the window, is built (launcher 1.53.0, behind the setting **Workflows (preview)**).

Stage 5, part 1 (training and testing on a rented vast.ai machine) is built (launcher 1.62.0, Trainer 5.26.0) and was
tried on two rented RTX 4090 on 2026-12-27 and 2026-12-28: one run to the end, and one whose runner was ended by force
during the training, resumed, then stopped.

Both machines were deleted by the workflow, for $1.13 at most together. Not tried on a real machine: one that runs out
of its hours, and one left stopped because a file is missing.

Part 2, captioning on a rented machine, is built (launcher 1.64.0, Captioner 2.15.0).

The Captioner's command was tried on four rented RTX 3090 on 2026-12-29, for $0.43 together: a stop during the download,
a machine whose hour ran out, and one run to the end (10 pictures, 20 minutes) that replaced a machine that was too slow
by itself.

All four were deleted by the command. Not tried on a real machine: the caption step started from the window, a whole
workflow with both rentals, and a machine that is stopped instead of deleted.

Since Trainer 5.35.0 a training machine that is far too slow is replaced as well (the rules are in `workflow-steps.md`),
tried on the pretend vast.ai only.

The pilot is the first step towards **RulZ AI Studio**, one app that holds every tool as a module. It builds **one
fixed, fully automated workflow**: collect pictures, prepare them, caption them, train a LoRA on them and test it. You set it up
once, approve it once, and it runs to the end.

It comes before the single window and before the visual Workflow Creator, because it settles what every module must be
able to do without its window. Part 1 is for deciding. Part 2 is for the agents that build it.

# Part 1: what it does

## The workflow

| # | Step | App that does it | Where | What you set |
| --- | --- | --- | --- | --- |
| 1 | **Collect** | RulZ Image Crawler | This PC | A website or a folder, what to keep in plain words, the most pictures |
| 2 | **Review** | The new window | You | Untick pictures that do not belong. Can be switched off |
| 3 | **Prepare** | RulZ Image Preparer | This PC | Crop around what (such as "person"), clean-up strengths |
| 4 | **Caption** | Rulz Training Captioner | This PC or vast.ai | A saved prompt, the trigger word |
| 5 | **Check** | Captioner and Trainer checks | This PC, no GPU | What counts as good enough. Can ask you to look |
| 6 | **Train** | RulZ AI Trainer | This PC or vast.ai | A training config you saved in the Trainer |
| 7 | **Test** | RulZ AI Trainer | Same place as step 6 | Test prompts, strengths, reference photos |
| 8 | **Finish** | The new window | This PC | Nothing: the LoRA, the test grid, the scores and the cost in one place |

## What you can count on

- **It keeps going without the window.** Closing the launcher does not stop a workflow. After a restart of the PC it
  shows as interrupted, with **Resume**.
- **Nothing is done twice.** Resume carries on at the picture or step where it stopped. A step can be run again with
  other settings without repeating the ones before it.
- **Your files are never changed.** Every step reads the folder of the step before and writes a new one.
- **It waits for a busy GPU.** If your card is in use it says by how much and waits. It never ends another program.
- **Each app still works on its own.** The apps gain a way to be started without their window; their windows stay.

## Money rules for vast.ai

1. **One approval, with the numbers.** You approve a *kind* of machine, not one machine, because the rent may happen
   hours later: which GPUs, the highest price per hour, the most hours, the disk and its price per day, and the **most it
   can cost**. You type that limit; there is no default.
2. **The app picks the machine when the step starts**, only within what you approved. Machines on the ignored list are
   never rented, and a favorite is taken first when it costs at most 15% more. If nothing fits, it waits, keeps looking
   for as long as you allowed, and then asks you. It never pays more than approved.
3. **GPU time cannot pass the limit, even when this PC is off.** Every rental carries its own timer from its start-up and
   stops itself. The Captioner's rentals have that today; the Trainer's only stop when idle, so an hour limit is added.
4. **The one cost that can go on is the disk of a stopped machine.** The timer can stop a machine but not delete it. So
   the approval shows that price per day, and when this PC is back on, the app fetches what is left and then deletes it.
5. **Deleted only when everything is safely on this PC**, checked file by file, test results included. If something is
   missing the machine is stopped instead, and the app says what is missing and what it costs per day.
6. **A last look.** At the end the app asks vast.ai about every machine this workflow rented and shows the answer: "No
   rentals left", or which one is and why.

How the runner keeps these rules is in `workflow-runner.md`, "Rented machines".

## The look

Everything new uses the **new RulZ look** from the design guide: left rail, 16px text, 48px controls, dark first with a
light theme.

The guide says never to mix the new and the old look in one app, and the launcher still has the old one. So workflows
get **their own window**, opened by a **Workflows** button in the launcher. That window is the start of the single
app: later modules move into it, and the launcher's own pages follow when they are redesigned.

| Screen | Built from these parts of the guide |
| --- | --- |
| **Workflows**: set one up | PageHeader, StepPath with each step's value, one card per step, ChoiceCards for the big choices, SummaryTicket with the number of pictures, the time where it is known and the highest cost, and the red **Start** |
| **Approve** | Dialog with the rental, the limit and what happens at the end |
| **Runs**: all workflows | ListRows grouped as *Running*, *Waiting for you*, *Finished* |
| **One run** | Band with the large ProgressRing ("Step 4 of 8, captioning 132 of 240"), StatTiles for pictures kept, time and money spent, then the steps |
| **Review** | A grid of pictures to untick, with **Continue** |
| **Result** | The winner, its scores, the test grid, **Open in RulZ AI Trainer** |

The guide has no part yet for five things these screens need: a step path that shows a *running* job, the list of a run's
steps, the grid of pictures to review, the captions to review, and the grid of test pictures. They were drawn for stage 0
from the guide's own values, approved, and added to the guide. The drawings are in `docs/workflow-screens/` for stage 3.

Every step that is set to vast.ai shows its own box "What may be rented", because captioning and training rent different
machines. The highest cost in the summary and in the approval is the sum of all of them.

## What the pilot leaves out

The visual editor, branches and loops, more than one workflow at a time, retraining by itself when a test scores low,
video, music and LLM training, and uploading or publishing. They belong to the Workflow Creator, which this prepares.

## Stages

Each stage is shipped by itself and useful by itself.

| Stage | Result | Needs from the owner |
| --- | --- | --- |
| 0. Drawings and contract | Pictures of every screen; the written rules the apps follow | Approve the drawings |
| 1. Runner | A background program that runs steps, survives a closed window and resumes. Tested with pretend steps | Nothing |
| 2. The apps' new commands | Crawler, Preparer, Captioner and Trainer can each do their step without a window, on this PC only. **Done 2026-12-20**: tested with pretend models, also all six steps through the runner | Nothing |
| 3. The window | All screens, in the new look. **Built 2026-12-21** (launcher 1.53.0, behind the setting Workflows (preview)): tested with a pretend `window.flow` and pretend steps; not yet seen in the real launcher | A look at it |
| 4. First real run on this PC | A small set from start to finish. **Done 2026-12-25**: see "Stage 4: the first real run" below | **A yes to use the GPU**: which card, how long |
| 5. vast.ai | Everything that rents, stops or deletes a machine; then captioning, training and testing on a rental | **A yes to rent**, with a limit |
| 6. Release | Wiki, release, and a list of what the Workflow Creator needs. **Done** (launcher 1.65.0): the button is on for everyone, the list is `workflow-creator-needs.md` | Nothing |

Stages 2 and 3 can run side by side after stage 1.

### Stage 4: the first real run

Done on 2026-12-25, by the owner in the Workflows window of the installed launcher, with Trainer 5.24.0, on a 16 GB card.
Every step ended `done`; no step failed and nothing had to be changed for the run.

| Step | Result | Time |
| --- | --- | --- |
| Collect, from a folder | 74 pictures | seconds |
| Prepare | 74 of 74, none left out | about 2 minutes |
| Caption | 74 captions, none flagged | about 3.5 minutes |
| Check | no problems, so it did not wait for a look | about 1.5 minutes |
| Train | 300 of 300 steps at 512 pixels, one LoRA of 84 MB; 12.8 GB of VRAM | about 25 minutes, 4 of them before the first step |
| Test | 40 pictures: 5 prompts, 2 seeds, strengths 0, 0.6, 0.8 and 1, scored against reference photos | about 10 minutes |

The average combined score rose with the strength: 3.1 without the LoRA, then 33.8, 44.4 and 50.0. The best was strength 1.

Seen for the first time in a real run:

- **An approval after a long wait.** The run waited 12 hours for the look at the captions. The runner had ended in between,
  and the launcher started it again on the approval.
- **A training on a local 16 GB card**, with a short config made for the test. The same config ran on a rented 24 GB-class
  card the day before, for comparison: about 0.75 seconds a step there, about 4 here.

Found by the run:

- A finished step showed its copying one short ("Copying the saves: 0 of 1", "Copying the test pictures: 39 of 40").
  Fixed in Trainer 5.24.1.
- The captions of the "Natural language" prompt do not hold the trigger word. That is fine for training, since the Trainer
  puts it in front of every caption, and the check asks for it only in captions the owner corrected.
- Run folders belong outside a synced Documents folder: the default place can lie inside a cloud-synced folder.

Not covered by this run: Stop and Resume in the middle of a real step, a check that says `look` or `stop`, a run with the
launcher closed, and the starting values of the check (still to be tuned).

Stage 3 also needs a control that the first seven drawings did not have: **Close anyway**, for a workflow of which it is not certain that all has
ended. Without it such a workflow keeps every other one from starting. Its drawing is screen 8 of the workflow drawings
(`workflow-screens/8-Close.png`), approved by the owner on 2026-12-21.

## Decisions

Decided by the owner on 2026-12-20:

- The eight native apps get web screens, and everything new uses the new look.
- The single app is called **RulZ AI Studio**. RulZ Studio was renamed **RulZ Render** (launcher 1.49.0), so that the two are
  not mixed up. Its folder and ids keep `rulz-studio`.

Decided by the owner on 2026-12-21:

- The PC is kept from going to sleep while a workflow works, from stage 3 on, with a switch to turn that off. Built in
  1.53.0 (`src/runner/awake.ts`).

Open, each with what happens if nobody changes it:

| # | Question | Default |
| --- | --- | --- |
| 1 | Stop for a review after collecting, and again after captioning? | Yes, both, each with a switch to turn it off |
| 2 | What happens to a rental at the end? | Deleted when every file is on this PC, else stopped |
| 3 | Own window in the new look, while the launcher keeps the old look for now? | Yes |
| 4 | Which steps may use vast.ai? | Caption, train and test. Collecting and preparing stay on this PC |
| 5 | May a workflow delete a *stopped* machine that still holds files it could not fetch? | No. It shows the price per day and asks you |

## What this means for the eight native apps

Training Captioner, Image Preparer, Image Organizer, Pose and Body Match, Clip Extractor, ComfyUI Launcher, Image Grid
and Image Tournament get web screens in the new look, one at a time, after the pilot.

- Preparer and Captioner come first: stage 2 already separates their work from their windows.
- The new-look previews already shipped inside the Captioner, Pose and Body Match, Image Grid and Image Tournament will
  be replaced by the web screens. Their layouts are still the starting point. No further new-look work is worth doing in
  the old toolkits.
- Until an app's web screens are ready, it opens in its own window as it does today.

# Part 2: how to build it

## Checked on 2026-12-20

"Run" means it was tried; "read" means it was only read in the code.

| Question | Answer | How |
| --- | --- | --- |
| Can the launcher's own program run a script with no window? | Yes, with `ELECTRON_RUN_AS_NODE=1`: the RunAsNode fuse is on in the installed launcher (Node 24.22.0) | Run |
| Can the runner reuse the launcher's code there? | `process.ts`, `keys.ts` and `vastApi.ts` import nothing from Electron, which is not available in that mode | Read |
| Does the Captioner's engine work without its window? | Yes, with one addition. Without a Qt event loop nothing was reported. With a `QCoreApplication` loop, three pictures were captioned by a pretend model server and reported correctly | Run |
| Does the Preparer's engine need its window? | The work (`crop.py`, `filters.py`, `ai_mask.py`, `ai_jpeg.py`, `shadows.py`) does not. The loops that use it, `SaveAll` and `CropAll`, are Qt threads inside `rulz/ui` | Read |
| Can the Crawler be driven from outside? | Yes, through its web API: `POST /api/runs`, its events, `pause`, `resume`, `cancel`, and `POST /api/history/{name}/export-dataset` into an empty folder | Read |
| Can a training run be queued from outside? | Yes: `TrainQueue` has a lock shared between processes. Only a running Trainer WebUI starts what is queued, and one that *starts* with runs waiting pauses the queue | Read |
| Can a LoRA test run from a command? | Yes: `python -m rulztrainer.loratest new` and `run` (`apps/RulzTrainer/docs/lora-test-contract.md`) | Read |
| What runs a Trainer send to vast.ai? | The `SendManager` inside the Trainer's WebUI process (`rulztrainer/vastui.py`), so the WebUI has to be running for the whole send | Read |
| Does a rental end by itself when this PC is off? | Captioner: stops at its hour limit, armed by the machine's own start-up script. Trainer: stops after N idle minutes, armed only at first contact, no hour limit found. Neither deletes | Read |

Not checked at all: a full run of any new command, anything on a GPU, anything on vast.ai.

## Parts

```
Workflows window  --reads/writes-->  run folder  <--reads/writes--  runner  --starts-->  job commands of the apps
(launcher, new look)                 (files)                        (own process)        (each app's own Python)
```

- **The run folder is the truth.** Window and runner never talk directly: the window writes a request file, the runner
  acts and writes state. Either one can be closed or crash without the other noticing.
- **The runner** is TypeScript in the launcher's source, built as its own file and started detached from the launcher's
  program in Node mode. It reuses `process.ts`, and from stage 5 `vastApi.ts` and `keys.ts`. One runner per Windows user,
  held by a named pipe, which Windows frees by itself when the runner ends.
- **The runner ends itself when there is nothing to run**: when the workflow is finished, or waits for you. **Continue** or
  **Resume** starts it again. So a workflow that waits for a week blocks nothing.
- **Updates.** Only while the runner is alive does the launcher refuse to update itself (`selfUpdate.ts`; `busyReason`
  gets a second wording, since today's speaks of installs) and to update, repair or remove an app the workflow uses. If
  an app's version differs from `approval.json` on Resume, its `check` runs again: pass, and the workflow carries on with a
  note; a newer contract version, and it asks.
- **Close this workflow** ends one for good, keeps its files, and says so if a rental is still there.
- **The apps own their formats.** The runner knows one contract, not the Trainer's queue or the Crawler's API. Each app
  translates.

## The job contract, version 1

**The full text is [job-contract.md](job-contract.md); where this summary differs, that one counts.** It generalises what
RulZ Render and the Trainer already use (`apps/RulzTrainer/docs/score-contract.md`). Good and bad cases are in
`tests/fixtures/job-contract.json`, which every app runs, as `send-to.json` does today.

```
<python> -m <app's job module> options --kind KIND
<python> -m <app's job module> check   --kind KIND --request REQ.json
<python> -m <app's job module> run     --kind KIND --request REQ.json --out DIR --watch-stdin
```

| Topic | Rule |
| --- | --- |
| Kinds | `crawl`, `prepare`, `caption`, `dataset-check`, `train`, `lora-test`, and `rental-end` for a machine that was held |
| Discovery | A `rulz-jobs.json` in the app's folder, named by the catalog as `rulz-receive.json` is: contract version and kinds. Missing: "Update RulZ Image Preparer first" |
| `options` | Lists the prompts, training configs and test sets saved in the app, with their whole content. What was approved is copied into the workflow, so a later change in the app does not change it |
| `check` | Quick, loads no model, uses no GPU. Says what is missing (a model file, a key, a setting) and what the job will need (GPU memory, disk). It runs twice: for every step at the workflow's start, where `"input": "later"` says the pictures do not exist yet, and again right before the step with the real folder |
| Output | One JSON object per line with the prefix `@rulz-job `: `options`, `check`, `progress`, `item`, `rental`, `note`, `error`, `done`. Everything else goes to the log |
| Exit code | 0 done, 2 an `error` was printed, 3 stopped or let go, anything else a crash |
| Stop | The user asked: the runner writes a file named `STOP` into `--out`. The command finishes the item in hand, **ends its long job too**, releases the GPU and ends with 3. After a time limit the runner ends that process tree only |
| Runner gone | The command's input closes. Short work ends as for a stop. A long job is **only let go**: it carries on and is found again by its start key |
| Resume | The same command again with the same `--out`. It keeps finished items whose source and settings have not changed |
| Files | Written as `.part` and renamed. Never writes outside `--out`, never changes the input |
| Result | `result.json` in `--out`: each item with its file, SHA-256, the item it came from, or the reason it was left out |
| Secrets | Never in a request, an event or a log. Commands read the shared key files themselves |
| Windows | Never opens one; `RULZ_BACKGROUND=1` is set |

**Long jobs that outlive the command** (training, anything on a rental): the command only follows them. Before it starts
one it writes a start key into `--out`; when it runs again it finds the job by that key and follows it, and never starts
a second. The Trainer already does this for sends and rentals. Stop and "runner gone" are two signals for this reason: with
one, a crash of the runner would cancel a training run.

**Where things are.** This PC is always home: a step on a rental is finished only when its results are here and checked.
So the next step always finds its input on this PC, and a lost rental costs one step at most.

## The run folder

```
<workflow folder>/<date>-<name>/
  workflow.json     the settings as approved, never changed afterwards
  approval.json     what was approved: limit, price, hours, apps and versions
  state.json        each step's state, written atomically
  requests/         window -> runner: start, pause, stop, continue, rerun a step
  events.jsonl      what happened, for the run page
  spend.jsonl       every rental: label, price, start, end, cost so far
  steps/1-collect/  steps/3-prepare/  steps/4-caption/  ...
```

Step states: `waiting`, `checking`, `waiting-for-gpu`, `running`, `waiting-for-you`, `done`, `failed`, `stopped`,
`interrupted`. The folder is chosen by the user. Paths follow the path rule of `docs/send-to-contract.md`. Before the
start the runner checks free disk space.

## Each step

**Collect** (`crawl`, in `crawler_app`). Starts the Crawler's own server hidden, on free ports and on the chosen card
only, drives it through the web API it has today, exports the result and ends what it started.

Settled in stage 2: no second server is needed, the Crawler's own classes run inside the command (`workflow-steps.md`),
also while the app is open. Uses the sign-in only if the user ticked it.

Whether `robots.txt` is followed is shown in the step's card, with the Crawler's own setting as it is. A run that pauses
because the model server is gone is restarted once, then fails.

**Review.** The window shows `steps/1-collect`, and after captioning `steps/4-caption`. Unticked pictures and corrected
captions are written into the next step's request; no earlier folder is changed.

**Prepare** (`prepare`, in `rulz`). Move the loops of `SaveAll` and `CropAll` into `rulz/batch.py` without Qt; the
window's threads call it too, so both give the same files. Pictures in which the crop prompt finds nothing are left out
with that reason, or kept uncropped, as set.

**Caption** (`caption`, in `captioner`). A `QCoreApplication` loop around `CaptionEngine` and `VastEngine`, with no
widgets. The command takes over what the window does today: writing captions, and answering `VastEngine`'s `ack`
(nothing may be destroyed before that). Captions flagged by `captioner/check.py` are written again once.

**Check** (`dataset-check`, in `rulztrainer`). `datacheck.run_check` on the CPU for duplicates, sizes and faces, together
with the caption flags. It writes the dataset as it will be trained, with the corrected captions, and checks that. Results are `ok`, `look` (waits for you) or `stop`. Starting values, to be tuned in stage 4:
fewer than 15 pictures is `stop`; more than 5% flagged captions is `look`.

**Train** (`train`, in `rulztrainer`). Takes the saved config, replaces only the dataset folder, the job name and the
trigger word, and has the Trainer validate it before anything else starts, at the workflow's start and not hours later.

- **Changed in stage 2**: on this PC the command starts the training itself; why and how is in `workflow-steps.md`. The two points
  that follow are the first idea, kept for the record.
- On this PC: the run goes through the Trainer's own queue, so it is in **Runs** like any other. The order matters: first
  start the WebUI hidden if it is not running and wait until it is up, then add the run. The other way round the WebUI
  pauses the queue.
- The queue file only says *paused*, not why. It gets a reason (`user`, `startup`, `failed start`). The workflow may lift
  only a `startup` pause, and only when its own run is the one waiting alone. A pause by the user is left as it is, and
  the workflow says that it waits for it.
- On vast.ai: through the Trainer's existing send (`apps/RulzTrainer/docs/vast-send-contract.md`), with its after-run
  choice. The send lives in the Trainer's WebUI, so the command starts the WebUI hidden and the runner checks that it is
  still there; if it is gone it is started again and the send picks itself up, as it does today.

**Test** (`lora-test`, in `rulztrainer`). Writes a spec for `loratest` from the saved epochs and the best save. No
reference photos: it renders and shows the grid without scores. A low score is reported, never acted on.

## GPU use

One GPU step at a time. Before one starts, the runner compares free memory on the chosen card with what `check` asked
for. Every GPU step is its own process that ends, so its memory is free again before the next one; the runner confirms
that with `nvidia-smi` and says so if it is not. A model server another app already runs is never stopped.

## Money

**One owner.** The app that rents a machine is the only one that rents, stops and deletes it: the Trainer through
`Market`, the Captioner through `VastEngine`. Each keeps its own labels and records. The runner only *lists* instances; a
test makes sure it never calls `destroy` from `vastApi.ts`.

- **The approval is the click.** The Trainer's `vast-send-contract.md` allows `rent` and `destroy` only from a click whose
  dialog shows price and effect. The contract gets an amendment: a workflow's approval is that click, within its GPU
  types, price, hours, disk and limit. Nothing else in it is loosened. Rent is sent once, never repeated; an unclear
  answer is searched for by label, and no other rent is allowed until it is settled.
- **Choosing the offer** happens in the app's command, right before the rent, from the approved filters. Today both apps
  expect one offer picked by hand, so this is new code in both.
- **The `rental` event** tells the runner the instance id, label, price, disk price, timer end and state at every change.
  `spend.jsonl` is written from these events, checked against vast.ai's own list. The last look goes by these ids and
  labels, and includes a rent whose answer was never settled.
- **The limit counts the worst case**: money spent so far, plus every running rental's price times the hours left until
  its own timer stops it, plus disk for that time. A rental whose worst case does not fit is not rented.
- **Hour limit on the Trainer's rental**: set at the rent and started by the machine's own start-up, as in the Captioner.
  Arming it at first contact, as today, leaves a gap: if this PC goes off between the rent and the first contact,
  nothing would stop the machine. If the timer is not running at first contact, the workflow ends the rental and says why.
- **Train and test on one machine.** Today a machine is stopped or deleted 3 minutes after its send ends, so before the
  test could start, and *leave running* arms no timer.
  - A workflow's send gets a fourth choice, *hold*: the machine stays, both timers stay armed. The end-of-run action
    then belongs to the last step on that machine, as its own command.
  - It follows the contract's rules with one change: today any test output on the machine turns *delete* into *stop*;
    for a workflow it may be deleted once the test files are on this PC and checked too.
- A training run that will not fit the time left is refused before it starts, when the Trainer knows its step time.
- The launcher's Rentals page shows the ids above as belonging to a workflow.

## The window

- A second window of the launcher with **its own entry page and its own stylesheet**: the comfortable look gives new values
  to the same variable names the launcher uses, so the two must not load together. It has `data-density="comfortable"` and
  the guide's `tokens.css`, copied unchanged into `src/renderer/src/flow/guide/`, as in the Trainer's `web/src/guide/`. A test forbids raw colours outside that folder.
- Two places in the rail: **Workflows** and **Runs**. RunCard and GPU Meters below them, then search, help, theme,
  settings.
- Components are ported from the Trainer's `web/src` (`Rail.tsx`, `GuidedPath.tsx`, `TrainSummary.tsx`, `RunBand.tsx`).
  Keep them in one folder with no launcher code in it: the native apps' web screens will use the same set.
- The launcher itself gets one secondary button, in its current compact look.
- Accessibility as the guide says: both themes, 1280, 1440 and 1920 wide, keyboard only, contrast, reduced motion.

## Tests

| What | How |
| --- | --- |
| Runner | Pretend commands that succeed, fail, hang, crash, print rubbish, ignore stop. End the runner at every state change and resume |
| Contract | The same fixture file in every app's tests |
| Each command | On a handful of small pictures with a pretend model; the same input through the window and the command gives the same files |
| Money | A pretend vast.ai: lost answers, a price that went up, a machine that never starts, this PC switched off before and after first contact, no offer that fits, destroy refused, test files missing |
| Existing behaviour | Every app's present test suite passes unchanged |
| GPU and vast.ai | Stages 4 and 5 only, each with the owner's yes |

## The pilot is done when

1. One approval leads to a finished LoRA and its test grid while the launcher is closed.
2. Ending the runner in the middle of each step, then Resume, repeats no finished picture, cancels no training
   run and starts no second one.
3. Stop leaves none of its programs running, its training run included, and the GPU memory free.
4. The collected pictures have the same SHA-256 at the end as when they were collected.
5. After a run on vast.ai no machine with its label is left, or the app names the one that is and why.
6. With this PC switched off at any moment after the rent, the machine stops by its own timer within the approved hours.
   When the PC is back, the app fetches what is left and deletes the machine.
7. Every screen passes the guide's checks in both themes.

## Who builds what

| Stage | Level | Builder | Reviewers |
| --- | --- | --- | --- |
| 0 | 2 | Orchestrator | Advisor on the contract |
| 1 | 3 | Opus, high effort | Codex, Antigravity, Grok in the background |
| 2 | 2 | Four agents side by side, one app folder each (Sonnet) | Codex |
| 3 | 2 | Sonnet | Codex |
| 5 | 3 | Opus, high effort | Codex, Antigravity, Grok in the background |

Shipping follows `.claude/ship.json`: one pull request per stage or app, version bumps, wiki pages.
