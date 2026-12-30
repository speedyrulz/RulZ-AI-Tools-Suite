# Run Analysis

The **Runs** tab reads a finished (or running) RulZ AI Trainer run, shows what happened, points out the problems the
numbers show, and builds a corrected config for the next run.

![Runs: likeness over steps, best checkpoints and probe images](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/trainer-optimizer/screenshots/03-runs.png)

It only reads the files the trainer wrote. It does not change a run folder.

## Find a run

Under **Find runs**, click **Find runs**. The app searches:

- the trainer's `output` folder (the trainer folder from [Settings](Trainer-Optimizer-Getting-Started#settings))
- runs downloaded from vast.ai instances: the download folder chosen on RulZ AI Trainer's **Fleet** page, else
  `.rulz_vast\runs` in your user folder (one folder per instance)
- the extra folders you listed in Settings
- one more folder you type in the box on this tab, for example `D:\Training\output`: either a run folder or a folder
  of runs

In each of those it looks at the folder itself and the folders directly inside it. A folder counts as a run when it
holds a `config.yaml` and either a `status.json` or a `likeness.jsonl`. Pick one in the **Run** list (you can type to
filter it).

A run from a much older trainer may show less, because older runs wrote fewer files. Damaged or missing files give
empty sections, not an error.

## The run at a glance

The header shows the job name, the model, whether the run finished (a run that is still going, or stopped early, shows
as not finished), and how many probe points and checkpoints were found.

**Your mark**: **Good**, **OK** or **Bad** in the header, with **Clear**, is your own verdict on the run. A click saves
at once, on this PC only (`marks.json` beside `settings.json`). The Recommend tab uses it to pick your best run (see
[Your runs](Trainer-Optimizer-Recommendations#your-runs)). Re-running the same job name in the same folder does not
pass the mark on to the new run.

### Live check

A run that is not finished gets a **Live check** section above its chart (0.29.0). It says how old the run's newest
data is and lists warnings, each with a word (**Warning** or **Problem**) and an icon:

- likeness peaked and is now falling (two or more probes after the best, and 8 points or more below it)
- a loss that is not a number, or steps the trainer skipped for non-finite gradients
- an out-of-memory error
- an Automagic learning rate that collapsed (checked once 20 rates are logged)

These are warnings only: stop a run in RulZ AI Trainer's Monitor or Fleet pages.

<details>
<summary>How it refreshes</summary>

Findings that are normal in the middle of a run, such as "still rising" or "low likeness so far", are not shown here.

- The section re-reads the run every minute and updates only itself, so the flaws and fixes you have ticked stay.
- **Reload run** re-opens the run in full.
- When the run is seen finished it says so and stops checking.
- A vast.ai run is only as fresh as its last pull to this PC.

</details>

### Did the fix work?

When you open a run that was trained from a next config made on this tab (see
[Make the next config](#make-the-next-config)), a **Did the fix work?** section under its chart compares it with the run
it came from (0.29.0):

- a verdict: **Better** or **Worse** when the best combined likeness moved 4 points or more (more when the probe seeds
  disagree with each other by more than that), **Too close to call** below that. It says so instead when a run has too
  few probes or the two runs' scores are on different scales. A run still going is compared as it is so far.
- each flaw (0.41.0): **Gone**, **Still there**, **New**, **Not reviewed** or **Cannot be judged**, with the reason, and
  your mark of both runs. A flaw found by a score is only called gone when the new run measured the same score
- a Before / After / Change table for face, body, combined and the best step
- the fixes applied, in words, and the settings that differ (40 rows at most)

A job name used twice is told apart by the time, the model and the changed settings. When they do not fit, the section says
that this run's settings differ from the export.

<details>
<summary>How it finds the run it came from</summary>

Every time you save, validate or queue a next config, the app adds a line to `exports.jsonl` beside its `settings.json`:
the new job name, the run it was made from, the fixes you ticked and the config file.

The parent run is the folder named in the log, else a folder found under **Find runs** with its job name (never the run
itself). If it cannot be found, the section names the job the config was made from and asks you to add its folder under
**Find runs**. A run with no log line shows no section. To see both runs' likeness on one chart, open them on RulZ AI
Trainer's Previous Runs page.

</details>

### The likeness chart

A line chart of **face**, **body** and **combined** likeness against the step. The lines use the same neutral tones as the
trainer's own chart (face solid, body dashed, combined thicker), so they stay readable in both looks. Hover for the
values. Without probes (the trainer's `probe_every` was off) the chart is replaced by a note.

For a race, the chart, best checkpoints and probe images all come from one racer: the winner, or the racer probed last
when there is none yet.

The chart uses the trainer's normalised scores where the run has them, and falls back to the raw ones otherwise.

### Best checkpoints

For face, body and combined likeness, the app shows the step with the highest score, the score, and the checkpoint file
saved nearest to that step (if one lies within about 5% of the step, or 50 steps). Under it are up to eight probe images
saved at that step. If the run did not keep images at exactly that step, the nearest saved step is used, and the app
says so. The grid shows small copies; click an image to see the original at full size.

When the step's own file is gone or was not downloaded, RulZ AI Trainer's best LoRA (`<job>_best` and the like) is offered
instead. A run that was resumed, or restarted after a GPU memory error, is read with its earlier logs.

**Copy to ComfyUI** (0.28.0), next to each best checkpoint file, copies it into ComfyUI's loras folder under a clear
name. It never replaces a different file without asking. Needs RulZ AI Trainer 4.14.0 or newer.

<details>
<summary>The name, the folder and files that are already there</summary>

The copy is named `<job>_step<step>_<face|body|combined>.safetensors`, in a sub-folder named for the model, so it shows up in ComfyUI's
LoRA list under that name. The folder is the one set in RulZ AI Trainer, else the first one the RulZ ComfyUI
Launcher knows. If the same file is already there, nothing is copied. If a different file has that name, the app asks:
**Keep both** (the copy gets `_2`, `_3` ...), **Replace**, or **Cancel**. It never replaces a file without that
choice, even one that appears while the copy runs. The copy runs the trainer's own code, so with a
RulZ AI Trainer older than 4.14.0 the app says it cannot.

</details>

Only images inside a run folder the app has found are ever shown.

### Best usable step

The best score is not always the step to use. This section (0.43.0) shows the highest combined score with no copied photo,
no lost body and a passed prompt check. If that is not the best scoring step, it says why, and what went wrong later.
**Copy usable step to ComfyUI** copies that step's checkpoint. A check the trainer did not make is named, never counted as
passed. Overfit scores and sharpness are shown as notes only.

If you held photos out of the training, it also shows where learning on them peaked. Without them it says that memorizing by
region cannot be judged.

### Race verdict

A race run gets a **Race verdict** card that says for each row whether it is **ahead**, **behind** or **too close to
call**. It is one seed, and the card names the seed to race next.

<details>
<summary>How the verdict is worked out</summary>

- **Score:** each row's mean combined likeness over the second half of the run, and its gap to `current`.
- **Ruler:** 4 points or the twin row's gap, whichever is larger. It never names a winner when the gap is smaller.
- **Rows that left:** a row the trainer stopped early is shown as having left the race. Rows are compared only up to the
  last step they all reached, and when the row they are measured against left the race there is no verdict.

</details>

Since 0.42.0 a **Both seeds** card follows when the other seed's run is found. A row is **ahead** or **behind** only when
both seeds say so; else it is too close to call, or the seeds disagree. It is preliminary until both runs trained to the
end. The final result is shown on the Recommend tab.

### Samples

The **Samples** section shows the run's sample images step by step, with the step of the best checkpoint marked, so you can see how the pictures changed around it.

Pick a **Step** in the list (the newest is shown first, and the best checkpoint's step is tagged); up to twelve images of that step are shown. If no samples were rendered at the best checkpoint's step, the app says which step is nearest.

![Samples: the run's sample images per step](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/trainer-optimizer/screenshots/07-samples.png)

Look at the images before you trust a score. The score is a number from a face and body model; the images tell you
whether the person is recognisable and the picture still looks right.

## What the numbers show

The problems the app can measure in a finished run, each with a severity, such as a LoRA that never got the likeness.

<details>
<summary>More details</summary>

The app checks the run for problems it can measure. Each finding is listed by its name, with a severity (the id in
brackets below is the one in the knowledge files). Thresholds are on the
trainer's normalised likeness scale.

| Finding | When it appears |
| --- | --- |
| No likeness: the person is not recognisable (`no_likeness`) | The best combined likeness stayed below 20 |
| Likeness still rising at the last probe (`slow_likeness`) | Still rising at the last probe (the best point is in the last 15% of probes and the last one is higher than the one two before) |
| Best checkpoint long before the end, then falling (`peaked_early`) | Best likeness came before 70% of the run and the last probe is at least 8 points lower |
| Likeness jumps between probes or seeds (`likeness_unstable`) | A spread of more than 35 points between probe seeds, or a median jump of more than 15 points between neighbouring probes |
| Prompts stop being followed: body renders turn into portraits (`lost_framing`) | Body probes were missing in at least two probe rounds, or prompt checks kept less than 60% of the framing, or drifted in at least 30% of checks, at the best point |
| Copies training photos (`memorized`) | A copy score of 0.6 or more, or a face or body overfit score above 1. When your photos already look alike, or the run allowed more, the copy limit is higher. The probe before training is not counted. Also when the gap to your held-out photos grew 15 points or more, to at least 15: the region is named (0.43.0) |
| Self-tuning learning rate collapsed (`lr_collapsed`) | With an Automagic or Keel optimizer, the learning rate was below 1e-5 for more than half of the logged steps |
| Out of memory (`out_of_memory`) | The log or the run status reports an out-of-memory error (shown as a bad problem) |
| Learning rate far from the recommended one (`alpha_lr_off`) | A LoRA run's alpha differs from its rank, and its learning rate, converted to alpha = rank, is more than 3 times above or below the recommendation for that model |
| NaN, noise or divergence (`nan_or_diverged`) | The loss was not finite or went above 100, the log mentions NaN or divergence, or the trainer skipped steps (shown as a bad problem) |

Three information lines can also show up: no likeness probes in the run (turn on `probe_every` with face and body
references), raw score scale (the run has only raw scores, so the thresholds above were skipped), and `alpha_lr`.

`alpha_lr` appears for a plain LoRA run whose alpha differs from its rank. A LoRA's update is scaled by alpha divided by
rank, so the line shows the learning rate the run acts like at alpha = rank, which is how RulZ AI Trainer sets its
rates. If the run had **Scale LR to alpha = rank** on, the line says the entered rate was scaled and what it trained at.
It is left out for full fine-tunes, LoKr and OFT, and for optimizers that set their own rate (Automagic, Keel, Hull),
except under isolation: there Automagic and Keel runs train with AdamW, so the line appears and says so. When there is a
recommended rate for the model, a converted rate more than 3 times from it becomes the warning `alpha_lr_off` above, and
one within 3 times is noted on the line; without a recommendation the line makes no comparison.

**Photos behind this** (0.44.0) sits under `memorized`. It names the training photos the copying probes came closest to, with
the steps, and shows them when it can find them. It only looks in folders you scanned, saved or gave, and never matches a
folder by a name that says nothing, such as `images`. If a picture is missing it says why, and you can give the folder.
Folders on a network share are not read. Nothing is changed or sent.

For a race (several racers in one run), the app analyses the winner, or each racer when there is no winner.

</details>

## What do you see in the images?

Some flaws the numbers cannot show. Under **What do you see in the images?** tick the ones you see in the probe or
sample images, for example plastic skin, washed colours, identity bleed or the same face for everyone. Hover a label for
its description. Ticked flaws are added to the detected ones.

Your ticks are saved on this PC as you click, and come back when you open the run again (0.41.0). When you have looked at
the images, tick **I have looked at this run**. Only then does a flaw you did not tick count as not there in
[Did the fix work?](#did-the-fix-work). If the run trains on after that, the box is empty again.

### Ask AI to look at your images

**Ask AI to look at these samples** sends up to 6 probe or sample images of one step to the AI helper you choose
(Claude Code, Codex, Grok Build or Antigravity) and asks which flaws from the list it sees.

> **These images leave your PC.** Every time, a dialog first shows exactly which images and which company's servers they
> go to. Nothing is sent until you press **Send**, and nothing is remembered.

<details>
<summary>What is sent, and what comes back</summary>

- **Sent:** the images, re-saved without metadata at most 1024 px. No paths, run names, prompts or trigger words.
- **The answer:** suggested flaws show with the images and a reason, and are ticked only when you press **Add to my
  ticks**.
- **No answer is not a clean bill:** if the AI declines (for example because of nudity) or answers in another form, the
  tab says so. That never means no flaws.

</details>

## Proposed fixes

Click **Propose fixes**. The app takes the detected problems that are warnings or worse, plus everything you ticked, and
looks up the fixes in the knowledge base: the model's own fixes first, then the general ones. A change the Trainer would
refuse beside the run's other settings is not offered.

Each fix shows the symptom, a confidence chip, the change (for example `learning_rate × 0.5`, or `at most` / `at least` a value,
or advice such as picking an earlier checkpoint) and the reason. The main fixes start ticked. Untick any you don't want.

When two fixes compete for the same setting, the alternative is shown under the fix it competes with, unticked. Ticking the
alternative unticks the other one.

## Make the next config

Under **Export the next config**, give the **Job name** (it starts as the next version name: `<job>_v2`, then `_v3`) and use the same
buttons as on the Recommend tab: **Save YAML**, **Validate**, **Queue locally**, **Queue on vast.ai** and
**Open RulZ AI Trainer**. They behave as described in [Recommendations](Trainer-Optimizer-Recommendations#5-export),
including what must be running for each queue to start.

The next config is the run's own `config.yaml` with the ticked fixes applied. Step counts stay rounded to the model's
step size. For **Queue on vast.ai** the dataset folders named in the config must exist on this PC.

A run is a clue, not proof. One run cannot show whether a fix works, so change one or two things and compare. To ask
why a run went wrong, click **Ask an AI why this happened** (see [Ask AI](Trainer-Optimizer-Ask-AI)).
