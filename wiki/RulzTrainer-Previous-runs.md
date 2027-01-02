# Previous runs

The **Previous Runs** tab keeps the likeness history of every run, a bit like TensorBoard, so you can lay runs over each
other and see which setup learned the likeness faster or higher, even after a later run reused the same job name.

This tab is in the classic UI (`/classic`); the new UI shows the same records under **Runs** and **Compare**. Each section
starts with the short version; open the boxes for the rest.

## Runs in the new UI (since 4.75.0)

The new UI's **Runs** place (http://127.0.0.1:7870/app/runs; the app opens in the new UI since 5.0.0)
shows the same records as this tab, together with the runs on this PC and the queue, in one list grouped by state:
running, queued, finished, stopped or failed.

- Filter chips, a place filter (this PC or vast.ai) and search narrow it down.
- Rename and remove work on the records as they do here. Since 4.137.0 the Remove dialog can also delete the runs' files
  (**Also delete the files of these runs**, off until you tick it).
- Comparing runs, Blind compare, Test LoRAs, model cards and sample-folder scoring are on the new UI's **Compare** place.

<details><summary>What a run's page shows</summary>

Click a run for its page, for a live run or an old one:

- **Overview**: a progress band (a ring with the share done, the step and the time left) beside the key numbers as
  tiles, then banners, a race's strip (*Continue from*, *Drop*), the newest pictures and the likeness and loss charts
  (since 4.133.0; one screen of numbers and charts before).
- **Pictures**, **Charts** (by steps or by training time), **Training maps**, **Log** and **Files** (downloads, *Copy to
  ComfyUI*, the ZIPs, the likeness spreadsheet, *Make report*, *Keep newest N*), and **Settings** (the run's settings).
- **Stop and save** (named *Stop* before 4.133.0) and **Kill** for the run going on this PC.
  *Stop and save* asks first: the LoRA is saved after the current step, then the run ends. A run on vast.ai has
  **Stop run** and **Download now** instead (since 4.104.0).
- **Save now** and **Sample now**, beside them while the run trains its steps: one save, or one round of samples, after
  the current step, and the run goes on (see [Getting started](RulzTrainer-Getting-started)).
- **Run again** (since 4.84.0): opens the run's settings on the new UI's Train page under a new run name, with an Undo.
  Each run's menu shows only what can be done with that run.

When a run's folder is gone or holds a later run, its page draws the likeness, identity and region sweep charts from
the record and says what was not kept (loss chart, samples, log, files).

</details>

<details><summary>What Compare has</summary>

| On Compare | Since |
|---|---|
| Two to twelve runs side by side: charts, probe pictures, **On one scale** | 4.97.0 |
| **Blind compare** and **Your votes** (the votes are shared with this tab) | 4.98.0 |
| **Test LoRAs** (tests started on the classic tab show there too) | 4.99.0 |
| **Settings that differ**, **Experiment**, **Average**, **Score folders**, **Model card** and **Upload to Hugging Face** | 4.100.0 |
| A race's configurations, one column each | 4.101.0 |
| **Intruder reduction**, in Test LoRAs | 4.105.0 |

</details>

## What is saved

Every run with likeness scores keeps a small history file, so its charts survive even after its LoRA files are deleted.

<details><summary>More details</summary>

Every run that has likeness scores writes one small file in `output/_history/` while it trains (a crash keeps what was
saved) and once more when it ends. It keeps what the Monitor's two likeness charts show, on the run's own normalized scale
(0 = a stranger, 100 = the references):

- **Identity similarity:** the mean face and mean body score of the sample images at each sampling step.
- **Likeness probes & controller:** the smoothed face, body and combined score at each probe.

It also keeps the run's name, start time, state, step count and the main settings (adapter, learning rate, loss and score
weights, and so on). Runs from before the history existed are imported from their job folders when the tab first opens,
or any time with **Import old runs**.

</details>

## Save folder

**Change save folder** moves the run history to another folder or drive.

<details><summary>More details</summary>

Since 4.2.0, **Change save folder** on this tab moves the run history out of `output/_history/` to a folder you choose
(another drive, say). The Fleet tab has the same button for its downloads (`~/.rulz_vast/runs` by default).

If the old folder holds data, pick one:

- **Move it there**: copied, checked file by file, then the old copy is deleted. A move that stops picks up where it left
  off, and can be cancelled only before it switches over.
- **Start fresh there**.

The new folder must be empty, new, or an earlier save folder of the same kind: a file that differs is never overwritten.
If the chosen folder goes missing, for example an unplugged drive, the tab shows a banner instead of making a new empty
one.

</details>

## Runs on vast.ai

Runs on your vast.ai instances are listed too, marked with the instance's GPU.

<details><summary>More details</summary>

Since 3.46.0 the runs on the vast.ai instances the **Fleet** tab watches are listed too. The **Where** column says
*This PC* or *vast.ai* with the instance's GPU (and, since 4.20.0, the run's cost), and the count line says how many
came from vast.ai.

- **Charts and spreadsheet:** from the run's downloaded `status.json`, or, if nothing was downloaded, from the scores
  the Fleet recorded while it watched the run.
- **Probe images, Saved files and Make report:** once that run's probes or files are downloaded (Fleet tab).
- **A run still training** is brought up to date whenever the Fleet records it.
- **Remove from history** hides a vast.ai run from this list for good. The Fleet's record and the downloaded files
  stay.

Runs on instances the Fleet never watched are not listed.

</details>

## Region sweeps and training maps

Two more cards compare how well each ticked run learned each part of the picture.

<details><summary>More details</summary>

Since 3.47.0 two more cards compare the ticked runs:

- **Region sweeps**: pick a region (subject, face, hair, skin, clothes or background) to see how much of its
  starting error each run removed, step by step. Training pictures are solid lines, held-out pictures dashed; each
  run keeps its colour from the likeness charts.
- **Training maps**: the runs' heatmaps over the same training picture, side by side. Pick the picture, map, noise
  level and step; a run with no capture at that step shows its latest one before it. *Learned* is measured on the
  same scale for every run by default, and all the pictures share one colour scale.

**Where they are kept**

- A run's sweeps are kept in its record. Its training maps are copied to `output/_history/<run>/maps/` when the run ends
  (a few MB); while it trains they are read from the job folder.
- Runs saved earlier get both from **Import old runs** while their job folder still holds them, and vast.ai runs from
  their download folder.
- vast.ai runs first listed under 3.46.0 get them since 3.49.1, the next time the page reads the Fleet's records (before
  that their sweeps showed only on the Fleet tab); a run whose download holds no sweep logs has none.

</details>

## Comparing runs

Tick runs in the table and their likeness charts are drawn over each other, so you can see which setup learned faster or better.

<details><summary>More details</summary>

1. Tick any number of runs in the table. It lists each run's start, state, steps, adapter, learning rate, last face, body
   and combined score, and its best combined score.
2. The two charts overlay them: one colour per run, solid lines for the face, dashed for the body and thick for the
   combined score. The *Show lines (all runs)* chips above each chart (Face, Body, Combined) switch that line on or off
   for every ticked run at once.

A race run draws each configuration's probe lines in its own colour, named after it; **Import old runs** adds that to
races saved before this existed, while their job folder is still there.

</details>

<details><summary>Rename, remove, export and download</summary>

- **Rename** gives a run a name of your own, which the table and the legends use.
- **Remove from history** deletes its history record only, with the probe pictures and training maps kept in it. The job
  folder, its LoRA files and samples are never touched.
- **Export spreadsheet** downloads each ticked run's likeness spreadsheet, the same file as the Monitor's: every
  probe's face, body and combined score as formulas, with the run's scale on an editable Scale sheet.
  - It is built from the raw probe scores the history keeps, so it works even after a new run has reused the job folder.
  - Runs saved before v2.9.0 have those scores only while their job folder still holds the run (opening the tab or
    **Import old runs** adds them then).
- **Saved files** downloads a ticked run's LoRAs (one picked in a dropdown, or all of them as a zip), its logs and
  settings as a zip, and every probe or sample image as a zip, while its job folder still holds that run. When a later
  run of the same job name has reused the folder, the section says so instead.
- **Copy to ComfyUI** (since 4.14.0) copies the picked LoRA into your ComfyUI `models/loras` folder; see
  [ComfyUI](RulzTrainer-ComfyUI).
- **Make report** writes a run report for each ticked run, a summary picture and a PDF, into the run's `report/`
  folder and downloads them to your browser, while its job folder still holds that run. See
  [Run report](RulzTrainer-Training-options#run-report).

</details>

<details><summary>Run it again: Open in Train tab, Queue again, Continue</summary>

**Open in Train tab** (one run, since v4.13.0) fills the Train tab with that run's settings under a free job name and
takes you there. The notice has an Undo. An old run that did not record all its settings leaves the rest at their
defaults, so check the model and dataset paths.

**Queue again** (one or more runs) adds each run to the queue again.

- **Seeds:** leave it empty to keep each run's seed, type `+1` to add one, or give a list such as `1-4` to queue every
  ticked run once per seed, named `<job>_s<seed>`.
- **Where:** choose **This PC** or, with a Fleet set up, **Fleet**.
- A run whose settings were only partly recorded is not queued.
- **On the Fleet** a file this computer sent for that run before goes along again only after you confirm the list it
  shows (4.69.1), and a run whose settings name a drive path of this computer is refused: pick the file on the Train tab
  and queue it from there.
- **A vast.ai run's settings** were written by the instance, so a network path in them is never looked up here: such a
  run is refused on This PC and by **Open in Train tab**.

**Continue** (a button on a row, since 4.21.0) shows for a vast.ai run whose newest training state was downloaded. It
continues the run on this PC, on an instance or on the same instance; see
[Resume points off the instance](RulzTrainer-Cloud-and-remote#resume-points-off-the-instance-4210). In the new UI
**Continue** also works for a run trained on this PC whose folder still holds a saved training state (since 4.96.0).

**Compare settings** (two to four runs) lists only the settings that differ, one column per run.

</details>

### Experiments (since v4.16.0)

Runs each setting several times with different seeds and tells you whether the difference between them is real or luck.

<details><summary>More details</summary>

Runs of the same settings can differ by several points, so one run each is rarely enough to tell two settings apart.
An experiment runs each setting several times with different seeds and compares them run by run:

1. Tick the runs to compare (each one becomes an *arm*), choose **Queue again**, give seeds such as `1-4` and an
   **Experiment name**. Every new run is tagged with that experiment and its arm. You can also set *Experiment* and
   *Arm* yourself on the Train tab (Job, Advanced).
2. As the runs finish, the **Experiments** section on Previous Runs scores each finished run once: the mean (or the
   best, or the last) combined, face, body or gold score from the second half of the run, or from a step you pick.
3. Its table shows each arm's runs, mean, spread and 95% interval, how often a run went over the copy limit, and how
   often probes kept their framing.

   Below it, one sentence per arm compares it with the baseline arm you choose, for example "B is ahead of A by 3.6
   points (95% interval 1.1 to 6.1): settled", or how many more runs per arm would give a good chance of settling the
   gap.
4. A last line pools every run in your history with exactly the same settings as the baseline arm, tagged or not, so
   earlier runs count too.

Each run counts once. The probe seeds inside one run share its weights, so they are not counted as separate results.

</details>

### Blind compare (since v4.17.0)

Shows the same test picture from two runs or two steps side by side without saying which is which, so you can pick by eye.

<details><summary>More details</summary>

The automatic face and body scores do not always agree with your eye.

1. Tick one run to compare two of its steps, or two runs, and press **Blind compare**.
2. It shows the same probe prompt and seed from both sides next to each other as *X* and *Y*, in a random order, with
   nothing that names the run or step.
3. Pick **X is better**, **Y is better** or **Same** (or press 1, 2, 3); after each vote it shows which was which.

In **Test LoRAs** the same button compares two columns of a test's grid.

**Your votes**, under the Experiments section:

- It counts wins, losses and ties per run and step (only blind votes count, and only your latest vote on each pair).
- It shows how often each automatic score picked the same side as you, for example "Combined agreed with you on 14 of 20
  votes (70%)".
- The votes are kept in `_votes.json` in the history folder; *Forget all votes* clears them.

</details>

<details><summary>Older runs, and runs still training</summary>

Runs saved since v4.13.0 keep all of their settings. Older runs get them from **Import old runs** while their job
folder still holds the run, and vast.ai runs from the settings file the Fleet downloaded.

A run that is still training updates on the page by itself.

</details>

### Steps or time

Draws the charts against training time instead of steps, to see which settings learn faster per minute.

<details><summary>More details</summary>

**Charts by Steps / Time** (above the charts here, on the Monitor and in the Fleet's run comparison) draws the charts
against training time instead of steps, so you can see which settings learn faster per minute, not just per step.
Training time is the seconds the optimizer steps themselves took: probes, samples, region sweeps, saves and setup are
left out, so runs with different probe settings still compare fairly.

The time axis counts whole minutes and hours, and hovering a point shows its time and its step. Your choice is
remembered in this browser.

- Runs from before v4.10.0 recorded no time, and neither does a run resumed from a training state saved before then.
  They are left out in Time mode, with a note naming them; nothing is estimated.
- **A race** keeps each configuration's own time (only the steps it trained). Its identity similarity and region sweeps
  do not say which configuration they belong to, so they are left out in Time mode.
- **In a relay race** a configuration's time counts only its own turns, although its score also builds on the leader's
  turns it continued from.
- **A parallel race's** configurations all share each lockstep step's time, so their time is not comparable with a race
  whose configurations take turns.

</details>

## Model card (since v4.31.0)

Writes a model card and Civitai fields for publishing a LoRA, and can upload it to Hugging Face. Private details are left out.

<details><summary>More details</summary>

**Model card** (tick one run) writes a card for publishing one of the run's LoRAs on Hugging Face or Civitai. It needs
the run's job folder to still hold a LoRA file (a run fetched from the Fleet often has none here).

1. Pick the LoRA file (the final file, or a checkpoint by its step).
2. Check the fields:
   - **Title** and **Repo file name**: neither uses the job name, since job names can be a person's name.
   - **Trigger word** and **Description**.
   - **Licence**: left empty, the card says the LoRA follows the base model's licence; LTX LoRAs carry the LTX licence
     already.
   - **Widget prompt**, if you like: shown with the sample images on Hugging Face.
3. Switch on **Include likeness scores** to add the scores of that file's own step, and tick the sample images to
   publish. None are ticked: they show the trained subject.
4. **Write card** writes the run's `card/` folder:
   - `README.md` (the Hugging Face card);
   - `civitai.txt` (Civitai's upload form fields, to paste);
   - a copy of the LoRA under the repo file name with a cleaned header (no job name, folders or prompts);
   - the ticked images as `images/sample_01.png` and on, re-saved without the text a PNG can carry.

</details>

<details><summary>The privacy check, and the upload</summary>

The card is checked for local paths, your user name, dataset folder names, e-mail addresses and tokens before it is
written and again before an upload; while one is found it is neither written nor uploaded. The job name is flagged
too, and allowed only when you tick that you want it.

**Upload to Hugging Face** sends the card, the cleaned LoRA and the images to the repo you name (`user/name`), in one
commit.

- A confirm lists every file and shows whether the repo exists and whether it is public; a new repo is private unless you
  switch that off.
- Nothing is uploaded without that confirm, and the upload is refused if the card or the repo changed after you
  confirmed.
- It uses the Hugging Face token already on this PC (`hf auth login`) or one you paste, which is kept only while the
  dialog is open.

You can also upload the `card` folder with
[Huggingface Manager](HF-Manager-Working-with-Files#uploading).

</details>

## Keep newest N for a finished run (4.32.0)

Frees disk space by moving a finished run's older checkpoints aside. Nothing is deleted.

<details><summary>More details</summary>

**Keep newest N...** (tick one run) frees space from a finished run.

1. It asks for a number (default 5), then shows how many step checkpoints and how many GB would move.
2. It moves the older ones into a `_trimmed_<date-time>` folder inside the run's job folder.
3. Nothing is deleted: delete that folder when you want the space back, or move the files back to undo.

- **What stays:** the final file, the best files (`_best`, `_best_face`, `_best_body`, `_holdout_best`), training states
  and everything that is not a step checkpoint. Each race configuration keeps its own newest N.
- A running or queued job is refused.
- During a run, **Checkpoints to keep** prunes as it goes, but it deletes the older files.

</details>

## Test LoRAs

Renders your finished LoRAs side by side at several strengths on the same prompts, to find which one, at which strength, looks most like your subject.

Not yet run on a real GPU: compare by eye too.

<details><summary>More details</summary>

Since 4.4.0 the **Test LoRAs** tab answers "which of my finished LoRAs is best, and at what strength?". It renders LoRA
files from your runs side by side on the same prompts and seeds, with the renderer the run's probes use, and scores
every picture the way the probes are scored.

1. **LoRAs.** Tick files (final, best and step saves) from the runs listed.
   - vast.ai runs count when their files are in the Fleet downloads folder. Runs whose files are gone are listed apart.
   - All LoRAs in one test must come from the same base model and LoRA layout; the tab says why when they do not.
   - Every layer in a file is rendered, also the ones a fine-tune kept from the run it continued. Layers the model does
     not have are left out, and a note on the test says how many. With two or more GPUs such a file stops the test
     instead.
2. **Prompts, seeds, strengths.** Probe presets or typed prompts, each marked face, body or both; a seed list; strengths
   from 0 to 2 (0.8, 1.0, 1.2 by default).
   - Size, steps, guidance and negative are the first run's sample settings, the same for every LoRA.
   - Strength scales the LoRA while rendering; 1.0 is exactly the probes' picture, and no file is changed.
3. **Seed soups (optional).** Average two or more of the ticked LoRA, LoKr or LoHa files into one more contestant.
   - OFT, BOFT, DoRA, GLoRA, combined and kohya (SDXL, Anima) files cannot be averaged here, and no soup is made under a
     config with DoRA.
4. **Where.** This PC's GPUs (a GPU a training job uses cannot be picked, and the training queue waits while a test
   runs), or a vast.ai instance in **Run on**, which uses the instance's own files and GPUs and is downloaded when it
   ends.
   - A test runs as its own process: reloading the page does not stop it, and **Stop** keeps what is finished.

</details>

<details><summary>Results and export</summary>

- **Grid:** rows are prompt and seed, columns are LoRA and strength, with each picture's score.
- **Table:** column means (face, body, gold, combined), the best strength per LoRA and the winner.
- **Scale:** when the LoRAs come from runs scored the same way, the numbers are on the run's own scale; otherwise on the
  references' scale, and the page says so.
- **Pick** puts a label on that run here in Previous Runs, and the picked strength is remembered for the file's
  [info card in ComfyUI](RulzTrainer-ComfyUI).
- Tests are kept and reopen without rendering again; **Export** saves the grid as pictures (8 x 8 per page), a
  spreadsheet and a PDF.

</details>

**A suggested file and strength (since 5.5.0).** Under the winner, **Suggested** names the file and strength the test
would take. It is advice only: its limits are not yet checked against many real tests, and the winner is still the
highest likeness.

<details><summary>Framing, softness, copies and how it suggests</summary>

The likeness score does not see everything, so a test also checks each column for:

- **Framing:** how many pictures kept the framing their prompt asks for (headshot, waist-up, full body). Prompts that
  name no framing are not counted.
- **Soft:** its pictures are much less crisp than in the other columns.
- **Copy:** a picture is very close to one of the run's training photos (the copy check, SSCD; a 99 MB download the
  first time; not run when the run's copy check is off or its dataset folders are not on this machine).

- **Also render without the LoRA** (ticked for a new test) adds one column of the base model alone, one more picture per
  prompt and seed, to compare against.
- **The suggestion** is the highest likeness among those that kept the framing, are not soft and copy nothing, at the
  lower strength when two are within 2 points. It shows what it counted and what it did not check, and says so when no
  save beats the model without a LoRA.
- Older tests open and export as before.

</details>

### Automatic test when a run ends

**Test the LoRAs when a run ends** is one switch for every run on this PC, off by default (the Monitor's *Queue*
section, or *Settings* > *This PC* in the new UI). A run that finishes is then tested before the next queued run starts:
its best save, its final one and its 2 newest step saves, at strengths 0.8, 1.0 and 1.2, plus one column without a LoRA.
That is up to 52 pictures, roughly 17 to 52 minutes. Sleep or shutdown waits for it.

Not yet tried on a real GPU: try one test by hand first.

<details><summary>What is tested, what is not, and what the queue does meanwhile</summary>

- The message names the winner ("Winner: the best save at strength 0.80 (combined 61.2)"), or says that no save beat the
  base model. It also says when nothing passed the other checks, for example because a picture copies a training photo. It
  holds the job name, the save, the strength and the score, no prompt, no picture and no folder. On a channel you already
  had, tick the two automatic test events under **Notifications**.
- Not tested, with the reason for the last run in the line under the switch: runs you stopped, failed runs, video, races, fine-tunes, LoRA Isolation and
  per-person runs, Wan 2.2 A14B, seed soups and noise checks, runs a workflow started, and runs that needed block swap or
  a split model without a **Sampling model**. The test loads the whole model on one GPU: set a Sampling model that fits
  to have those tested. A run that its own patience rule ended early is tested.
- A run, a LoRA test or a scoring you started by hand goes first, however long it takes. If an intruder reduction run
  keeps the GPU busy for 60 minutes, or the test cannot start, it is dropped with a message and the queue goes on. **Stop** in Test LoRAs ends a running test, and the queue goes on too.
- A restarted WebUI goes on with a test that waits or runs. A run that ends while the WebUI is closed is not tested.
- It never records a **Pick** for you, and a vast.ai instance does not test by itself yet.

</details>

### Also load

**Also load (since 5.7.0)** adds up to four other LoRAs, each at a fixed strength (0 to 2), to every picture of a test: a
detail or style LoRA you will use together with yours. This PC and one GPU only for now. Not yet run on a real GPU:
compare with ComfyUI at the same strengths.

<details><summary>How Also load works</summary>

- The column without the LoRA has them too, so it shows what your LoRA adds on top of them.
- Results and exports name each file, its strength and how many of its layers matched the model. A partial match warns,
  and a file that matches nothing stops the test.
- OFT, DoRA, combined and GLoRA files cannot be added, nor can a test on a vast.ai instance or on two GPUs use them.
- The scores include these files' effect, so they do not compare with the run's probes.

</details>

<details><summary>Limits</summary>

- Runs that render video clips (`probe_frames` above 1) cannot be tested.
- Two or more GPUs need plain LoRA, LoKr or LoHa files covering the same layers. GLoRA, OFT, BOFT, DoRA, combined and
  kohya files need one GPU.
- Large models may not fit a 16 GB card (use an instance).
- One test makes at most 2000 pictures.

</details>

## Intruder reduction (since 4.59.0)

Turns down the new directions a finished LoRA added that the base model has nothing like, and saves the result as a new LoRA next to the original. Experimental: not yet tested on real weights.

<details><summary>More details</summary>

A LoRA learns its subject, but in some layers it can also add whole new directions that nothing in the base model
resembles. On a character LoRA that can show as training rooms and outfits leaking into the probes, or full-body probes
turning into portraits.

The paper behind this tool ("LoRA vs Full Fine-tuning: An Illusion of Equivalence", Shuttleworth et al., 2024) calls them
intruder dimensions and ties them to forgetting. The tool is ported from PEFT 0.22.0's `reduce_intruder_dimension`
(Apache-2.0).

- **How it finds them:** in each layer, the top 10 directions of the base weight plus the LoRA's change are compared
  with all of the base weight's own directions. One whose closest match has a cosine below 0.5 is an intruder. A quick
  low-rank pass picks the layers that get the full check.
- **What it changes:** each intruder is turned down to lambda of its size (0.75 by default; 0 removes it).
  - You get one new LoRA per lambda, named `<file>_intruders-l0.75.safetensors`, next to the original. It never
    overwrites a file.
  - The change is saved exactly: a layer with k intruders gets rank r + k, and layers without any are copied unchanged.
  - The new file keeps the original's layout (ComfyUI, PEFT, folded, comfy_ab or kohya) and loads in ComfyUI like any
    LoRA.
- **The cost:** PEFT warns that it "comes at a cost of task accuracy". Here that means some likeness can go with the
  intruders. Try 0.75 first, then 0.5, and compare both with the original in Test LoRAs.
- **What it needs:** the run's `config.yaml` next to the LoRA.
  - The base model is loaded from it the way the run loaded it, on the CPU, one layer checked at a time, so memory is the
    model plus a few hundred MB.
  - On the CPU a big model takes hours; you can pick a GPU to run the checks on.
  - If the run's base model files are no longer on this PC, they are fetched again as a training run would (that can be
    many GB).
- **What it refuses:** DoRA, LoKr, OFT, BOFT, LoHa, GLoRA and other files that are not plain LoRAs, PEFT files whose
  alpha is not their rank, and Wan 2.2 A14B LoRAs (two experts).

</details>

<details><summary>Running it, in the tab or from the command line</summary>

In the **Test LoRAs** tab, the **Intruder reduction** section picks a LoRA of a run on this PC and runs the tool in the
background (CPU by default; a GPU that a training job or a test uses cannot be picked).

- It shows progress, can be stopped, and reports how many directions were turned down in how many layers.
- **Test in LoRA tester** fills the tester's form with the original and the new files at strength 1.0. This works for
  every file layout, kohya files (SDXL, Anima) included: the tester fits its slots to each file's ranks.

From the command line, in the trainer's folder: `python -m rulztrainer.intruders <lora> --lambda 0.75 0.5`
(options: `--top-k`, `--threshold`, `--no-lowrank`, `--device cpu|cuda:N`, `--config`, `--quant`).

</details>

## Scoring sample folders

Scores the sample folders of finished runs from any trainer (ai-toolkit, OneTrainer, Fizgig or this one) on the same scale, in one spreadsheet.

<details><summary>More details</summary>

The **Score sample folders** section of this tab compares finished runs from any trainer (ai-toolkit, Fizgig,
OneTrainer, or this one) on the same scores, in one spreadsheet. It needs only their sample pictures:

1. **Face references** and **Body references**: your reference photos, files or folders, one per line (the same kind
   you tick as *Face ref* and *Body ref*).
2. **Baseline folder**: the base model's renders of the same sample prompts *without* a LoRA. Its face pictures are the
   face score's zero and its body pictures, 4 to 8 seeds of the body prompt, are the anchored body score's zero.
3. **Runs**: one per line, `name = folder`. Sub-folders are included. A picture whose file or folder name says *face* is
   scored for the face, *body* for the body, and neither for both. Its step comes from the file name (`step000200`,
   `200.png`).
4. **Face weight %** sets the face's share of the combined score (70 by default).
5. **Score and export** shows the progress, then each run's late average (from half of the largest step on), and
   downloads the spreadsheet, also saved in `output/_compare/`.

</details>

<details><summary>What the spreadsheet holds, and the command line</summary>

| Sheet | What is on it |
|---|---|
| *Summary* | each run's late face, gold face, body and combined score, how much its body varies between checkpoints, its best checkpoint, and three charts |
| *By step* | each checkpoint's scores |
| *Pictures* | every raw score |
| *Scale* | floors, levels, weights and late step you can edit: every score follows |

Five runs of ten checkpoints take about a minute and a half on an RTX 5060 Ti once the models are downloaded.

Without the WebUI (one `--run` per run):
`python -m rulztrainer.score_folders --face-refs <folder> --body-refs <folder> --baseline <folder> --run "name=<folder>"`

</details>

<details><summary>Comparing ticked runs on one scale</summary>

Runs trained with different face / body scale settings (or before a default changed) score on different rulers.

- Switch on **Compare on one scale** above the likeness chart and set the face span and curve, the body span and curve
  and the face weight: every ticked run and the table are rescored with those, each still from its own step-0 floor and
  references.
- **Recommended** fills in face 1.1 / 3, body 1 / 1 and 80% face, which spreads the face lines apart and keeps the body
  (which rarely differs between runs) from swinging the combined score.
- Runs saved before v2.9.0 need their raw probe scores for this; a note names any that stay on their own scale.

</details>

<details><summary>Comparing probe images</summary>

Below the charts, *Probe images* shows the ticked runs' probes side by side: choose Face or Body and a probe step (the
arrows step to the previous or next probe).

- **Layout:** the images are grouped by test picture (*Face probe 1*, *Face probe 2*...), with every ticked run (or each
  racer of a race) side by side in a square grid under each, scored face / body / combined. A run with no probe at that
  step shows its latest one before it.
- **Two images, large:** tick the box in the corner of any two images, from any run and any step, to open them side by
  side.
- **Different tests:** a note warns when the runs used different probe settings, since their probes are then not the same
  test.
- **Kept with each run,** so reusing a job name does not lose them; runs from before v2.4.0 get theirs with **Import old
  runs** while their job folder still holds that run.

</details>

<details><summary>Older runs, and what the scores mean</summary>

Runs saved before the face scale was stretched (see [Character LoRAs](RulzTrainer-Character-LoRAs)) used the plain face scale, so
their face numbers read higher than a new run's for the same likeness; compare those with care.

See [Character LoRAs](RulzTrainer-Character-LoRAs) for what the scores mean.

</details>
