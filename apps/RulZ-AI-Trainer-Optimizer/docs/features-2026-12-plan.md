# RulZ Trainer Optimizer: plan for the 5 bug fixes and all 8 features

Status: approved by the owner on 2026-12-24, including fix 6 of step 1. Built one step per release, from 0.40.2 (0.40.1 is the audit release)

Scope: `apps/RulZ-AI-Trainer-Optimizer/`, its pages in `wiki/`, and `catalog/trainer-optimizer/README.md` (an exact copy of
the app's README that a test compares). RulZ AI Trainer and the other apps are not changed.

## Order: 7 releases, one pull request each

| Step | Version | Contents | Depends on |
| --- | --- | --- | --- |
| 1 | 0.40.1 | The bug fixes | - |
| 2 | 0.41.0 | Idea 1: remember ticked flaws, judge fixes by them | step 1 |
| 3 | 0.42.0 | Idea 2: two-seed race | step 1 |
| 4 | 0.43.0 | Ideas 3 and 5: held-out results, best usable checkpoint | step 1 |
| 5 | 0.44.0 | Idea 6: photos behind the flaw | steps 1 and 4 |
| 6 | 0.45.0 | Ideas 4 and 7: "Ready to train?", saved people | step 1 |
| 7 | 0.46.0 | Idea 8: hints from your runs of other people | step 3 (its Undo) |

Idea 8 is last because it gets better the more runs you have marked. You can stop after any step.

## Rules for every step

- New files (`flaws.json`, `races.json`, `people.json`) sit beside `settings.json` on your PC, are written atomically, and a
  damaged one is moved aside, never overwritten. `marks.json` keeps its format.
- Past results never change a recommendation by themselves. It takes a click, and there is an Undo.
- Missing data is said ("not checked", "cannot be judged"), never read as fine. Older runs and trainers keep working.
- Nothing from the three new files, and no matched photo, goes to Ask AI.
- Everything works in the old and the new look.

## Step 1: 0.40.1, bug fixes

1. **Reused job name blocks the local queue.**
   - The queue helper reads the waiting names (under the queue's own lock) and the running job (the trainer's
     `.webui_job.json`, counted only while that process is alive), then uses the trainer's own `settle_job_name`.
   - It returns the final name as data, and the app shows it. The vast.ai queue already renames; its new name is read too.
   - If the name changed, a second line is added to the export log, so "Did the fix work?" still finds the run.
   - A trainer without the naming code: the app checks for itself and refuses a taken name with a clear message.
2. **False "memorized".** Read `copy_baseline`, skip the probe at step 0, and use one shared limit: the highest of 0.6 (the
   app's own measured floor), the run's `copy_max`, and baseline + 0.1. Steps 4 and 5 use the same function.
3. **Wrong run in "Did the fix work?".** New log lines also store the model and the final values of the changed settings. A
   match needs the name, a config newer than the export, and those values. Dataset folder names are not required, because
   vast.ai renames them. A name match with other values is shown as "settings differ from the export", not hidden. Old lines
   use the name and time only.
4. **Empty GPU memory.** A warning on the recommendation, with the Detect button beside it.
5. **Forgotten variant.** Remembered per model.
6. **Ask AI sends names (found while planning).** The context holds the full dataset folder path, the trigger word
   and the sample prompts, so a folder named after a person sends that name to the AI provider. The fix sends the number
   of folders and a placeholder instead.

## Step 2: 0.41.0, remember the flaws you tick

- `flaws.py` + `flaws.json`, keyed like marks: the ticks, whether you reviewed the run, the time. Saved on each click,
  restored when the run is opened.
- An **I have looked at this run** box. Only then does "not ticked" mean "not there".
- "Did the fix work?" lists each flaw as gone, still there, new, not reviewed or cannot be judged. Flaws found from numbers
  count only when both runs have that signal. The likeness verdict stays, with both runs' marks beside it.

## Step 3: 0.42.0, one answer from a two-seed race

- The second-seed box queues both seeds, and the shown time and cost double with it. Each seed reports separately. If the
  second fails you get **Queue seed 2 only**, so the first is never queued twice.
- `races.json` gets an entry when a race is saved or queued: model, person, setting, the value it was compared with, rows,
  both seeds and final job names. The setting cannot be recovered reliably from the run folder alone.
- The two runs are paired by their rows and seeds, not by name. A row counts only when it is ahead, or behind, on both. A row
  that left either race gets no verdict.
- The Runs page shows the joint verdict and saves it. The Recommend row then says, for example, "Your race on this person
  (2 seeds): LoKr 4 ahead of LoRA".
- **Use this side** appears only for the same model and person, and changes only the settings that side changes.
- One general "applied change" with Undo replaces the current recipe-only one. Step 7 uses it too.

## Step 4: 0.43.0, held-out results and best usable checkpoint

- Read `region_sweep.jsonl`, or the winner's own file in a race. Repeated steps after a resume are cleaned up, and rows
  measured from an already trained start give no finding.
- When the training / held-out gap grew by at least 15 points and ends at 15 or more (the trainer's rule), "memorized" names
  the region. The step where held-out learning peaked is shown. Without held-out photos it says so.
- **Best usable step**, beside the best scores: the highest score not above the copy limit, with no lost bodies and a passed
  prompt check. It says what went wrong after it, and offers Copy to ComfyUI or says no checkpoint is near.
- Overfit scores and sharpness are shown as notes. They never rule a step out: the trainer itself does not trust them that far.
- A shorter step count is offered, unticked, only when no ticked fix changes the learning rate or schedule.

## Step 5: 0.44.0, photos behind the flaw

- Under "memorized": each photo that was the closest match in probes above the copy limit, how often, and whether it is half
  of a near-duplicate pair. Loss-watch results are added when the run has them.
- Runs from vast.ai hold the rented machine's paths. The app looks only in folders you scanned or saved on this PC, or asks you
  once for the folder. A name found twice is shown without a picture.
- Only those matched photos can be shown in the page, never a whole folder. Network paths from a run's files are refused
  before they are touched.
- The app only lists photos. It never moves or deletes one.

## Step 6: 0.45.0, "Ready to train?" and saved people

- A short **Ready to train?** summary above the three existing check blocks, which stay. New checks: digits or symbols in the
  trigger (a `10_name` folder is offered as `name`), empty GPU memory, too few or many photos, low resolution. Small and
  duplicate photos are listed by file name.
- It says "Fix first", "Worth a look", or "Nothing found", and names any check still running or not run. It blocks nothing.
- `people.py` + `people.json`: folders, trigger, model, variant, goals, GPU memory and base config, saved when you press
  Recommend. Pick, rename or delete. The job name is not restored.
- Picking a person first clears the old scan, recommendation and export, so two people's data can never mix. A test covers
  switching between two people on the same model.

## Step 7: 0.46.0, hints from your runs of other people

- For the chosen model: which settings your Good runs of other people used, against your Bad ones. Marks only, never scores.
- A person is the trigger plus the dataset folder names, so one shared trigger does not merge everyone.
- Learning rate is counted only among runs with the same optimizer, rank and alpha only within the same LoRA type.
- Shown only with Good runs of at least 2 other people, always with the counts. Marked runs without stored settings are counted
  and said.
- **Use this recipe** takes one run's whole recipe, labelled with the run it came from, with Undo.

## How each step is built and checked

- One Sonnet agent per group of files that do not overlap. I read every diff and run the tests myself. A fresh Sonnet then
  reviews it; step 1's queue and matching fixes get two reviewers.
- New tests with made-up runs, the full test suite, and the page opened in a browser in both looks.
- README (and its catalog copy), DESIGN.md, the wiki pages and the version number in the same pull request.
- When CI is green: merge, then the tag and release follow automatically, as this repo's rules say.
- Tests today, before any change: 1139 passed, 35 skipped, 2 failed. The reviewers traced both failures to this cloud container, not the app.

## Needs your PC (I cannot check these here)

1. Queue the same job name twice while the trainer's WebUI is running.
2. Open a few real finished runs and compare "memorized", the held-out peak and the best usable step with what you see.
3. Run a small two-seed race. It uses your GPU, so you start it.
