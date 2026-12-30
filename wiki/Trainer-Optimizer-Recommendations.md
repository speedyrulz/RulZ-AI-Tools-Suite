# Recommendations

The **Recommend** tab turns a model, a dataset and a goal into a table of starting settings for a character LoRA in
[RulZ AI Trainer](RulzTrainer), and then saves, checks or queues the config.

![Recommend: model, dataset, goals and the settings table](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/trainer-optimizer/screenshots/01-recommend.png)

> The recommendation is a starting point for **one person's character LoRA**. The app has never been checked
> against a finished training run. Read the confidence rating on each row before you trust it.

## Saved people

Pressing **Recommend settings** with dataset folders saves the person (0.45.0): folders, trigger word, model and goals. Next
time, pick them under **Saved people**. The page is cleared, filled for them, and their folders are scanned again.

**Rename** and **Delete** change only this list, never your photos. The list stays on this PC and is not sent to Ask AI.

## 1. Pick a model

Under **Model**, choose the RulZ AI Trainer model to train on. The model's summary appears under the list, with a
**Facts** section you can open: the things worth knowing about that model, each with a confidence rating.

Some models have **variants**, chosen in the **Variant** list that appears under **Model**:

- **MiniMax H3:** **FL2VA** (first-last frame) and **Ref2VA** (reference images). The variant changes the model path in
  the config.
- **Z-Image:** **Base** (the checkpoint to train on, no training adapter, previews at 30 steps and CFG 4) and **Turbo**
  (8-step distilled, trained with the training adapter, previews at 8 steps and CFG 1).
- **Anima:** **Base** with previews on Anima Turbo (the default), **Base** with previews on Base itself (20 steps, CFG
  4.5, slower), and the community **2.9B** model (its own model path, previews on itself).

How much evidence stands behind each model differs a lot, see [Knowledge Base](Trainer-Optimizer-Knowledge-Base).

## 2. Scan your dataset

Point it at your dataset folder or folders; it counts the pictures and captions, measures their sizes, finds near-duplicates and warns about problems.

<details>
<summary>More details</summary>

Under **Dataset**:

1. Type or paste the folder or folders that hold your images (or clips) and their caption files, **one folder per
   line**, for example `D:\Training\datasets\my_character`.
2. Optionally type the **trigger word**. If you leave it empty, the app makes one from the first folder's name
   (lower case, with only letters, digits and `_` kept).
3. Click **Scan folders**.

The scan shows the number of images and videos, how many have a caption file, the median megapixels, the shortest side,
near-duplicates, how many images are under 512 px, and the aspect ratios. It looks through each folder and all its
sub-folders (hidden ones are skipped). It reads images only to measure them.

It warns you about:

- no images or videos found, or a file it could not read
- images with a side below 512 px
- possible near-duplicate pairs
- a trigger word in the captions that differs from the one you typed

Under the scan, **Caption checks** (0.28.0) list captions that lack the trigger word you typed, are very short (fewer
than 3 words) or very long (over 200 words), or describe traits that never change, such as hair or eye colour or freckles
(the model then ties those to the words instead of to your trigger). Each check has a **Show files** list of the file
names (the first 50). Change the trigger word and the checks run again.

The scan is optional. Without one, the recommendation uses defaults for the dataset size, and no dataset folders are
written into the config.

</details>

### Ready to train?

After a scan, this summary (0.45.0) puts all checks on the page in one place: **Fix first**, **Worth a look** or **Nothing
found**. It names any check that was not run, is still running or is out of date. It is advice and blocks nothing.

### Dataset check

Under the scan, each dataset folder shows RulZ AI Trainer's own dataset check: how many photos are headshots, waist-up
and full body. Needs RulZ AI Trainer 4.18.0 or newer.

**Run the trainer's dataset check** can take many minutes. It writes a `.rulz_cache` folder inside the dataset folder and
downloads the face and pose detector models the first time.

<details>
<summary>What it shows and how it runs</summary>

- **Warnings** from the trainer: near-duplicates, faces too small or cut off.
- **Dataset rules** that apply: few close-ups, one framing only, no distant shots.
- **Saved results:** it reads the check the trainer saved in the dataset's `.rulz_cache` folder and says when the photos
  changed since.
- **How it runs:** the way the trainer's Dataset page does, on the CPU, never the GPU.

</details>

## 3. Set your goals

Choose **Likeness**, **Balanced** (the default) or **Quick test**, face only or face and body, where it will train and how much GPU memory it has.

<details>
<summary>More details</summary>

| Goal | Choices |
| --- | --- |
| What you want | **Likeness** (the most faithful identity), **Balanced** (identity that still follows prompts, clothes and scenes, the default) or **Quick test** (a fast first try) |
| What to cover | **Face only** or **Face and body** |
| Where it will train | **This PC** or **vast.ai** |
| **GPU memory (GB)** | The memory of the card you will train on. **Detect** reads it with `nvidia-smi` (it only asks the driver, it does not load anything on the card). Type it yourself for vast.ai |
| **Base config** (optional) | A RulZ AI Trainer `config.yaml` from an earlier run or the WebUI. Its model and hardware settings (model paths, quantisation, block swap, attention, devices) are kept; the recommendation changes the training settings only. It is ignored, with a warning, if it is for a different model |

Click **Recommend settings**.

</details>

## 4. Read the settings table

Each row is one setting with its value, the reason for it, a confidence rating and its sources.

With likeness probes on, the table also has `likeness_patience` 5 (0.29.0): RulZ AI Trainer's own early stop, which
ends a run after five probes without a new best so it does not wear past its peak. The trainer's own wizard sets the
same value. A model whose recipe sets its own value keeps it; with probes off it is left out.

<details>
<summary>More details</summary>

Under **Recommended settings** you see the number of steps and then the table:

| Column | What it tells you |
| --- | --- |
| **Setting** | The key in RulZ AI Trainer's config, such as `lora_rank` or `learning_rate` |
| **Value** | What the recommendation sets it to |
| **Why** | The reason, in a sentence or two. It often says what the evidence disagrees on |
| **Confidence** | How much evidence there is: see below |
| **Sources** | Where it comes from: the kind of place, the month, and how many people agreed. No names. Settings that come from the trainer's own defaults show **RulZ AI Trainer setup wizard** |

Above the table you may see warnings (for example that some settings are reasoned defaults without direct evidence) and
notes from the rules that matched your dataset. Below it are **How to judge the checkpoints** (the strength, sampler,
steps and CFG to test with, and tips such as saving often because checkpoints are not monotonic) and **Open questions**,
the points nobody has settled.

How the numbers come about: the model's starting recipe is adjusted by rules that look at your image count, goal, focus,
GPU memory, target and captions. The step count follows from the number of images, repeats and batch size, within the
model's own minimum and maximum. Saving, sampling and likeness probes happen about ten times over the run. Probes are
off when no dataset folder was scanned.

Some rows follow from the model or the optimizer:

- **LoRA Isolation** (`isolation`) starts on, when there is a trigger word and the dataset holds photos only, for MiniMax
  H3, MiniMax-H3-Image, P-H3-Image, LTX-2.3, LTX-2.5 and Wan 2.2 TI2V-5B. The recipes of the other models turn it off.
  The trainer refuses it for Wan 2.2 A14B (T2V and I2V), for Ostris MGIT and with video clips.
- **Learning rate** is left out when the chosen optimizer sets its own rate (Automagic and Keel 3 families), except
  for Ideogram 4.
- **Rank and alpha** are left out for OFT, and for Ideogram 4 when it uses LoKr.
- **Timestep shift by image size** (`resolution_shift`) is on for Krea 2, Qwen-Image 2.1, FLUX.3 Klein, MOSS-Image,
  Ideogram 4 and FIBO 2, unless the timestep sampling is `reference`, which already carries the shift.
- **Model source** is `hf` for LTX-2.5, which reads only its Hugging Face repository.
- **Preview recipe** (`preview_recipe`) is Fizgig's since 0.48.0, when your RulZ AI Trainer is 5.32.0 or newer: it sets the
  steps, CFG, LoRA strengths, sampling model and probe size [listed here](RulzTrainer-Training-options#samples), over the two
  points below.
- **Preview helper (turbo LoRA)** starts as `auto` for the models that have one, so previews run fast. A model's recipe
  can leave it empty instead (for example MOSS-Image and FLUX.2 Klein 9B).
- **Sampling model** (`sample_model_path`) is the distilled model for FLUX.2 Klein 9B since 0.40.0, with samples and
  probes at 4 steps and CFG 1. To sample on Base instead, empty it in RulZ AI Trainer and set 40 steps and CFG 4.5 for
  both the samples and the probes.

</details>

### Confidence ratings

How sure the recommendation is, from measured to guessed, shown as a word and an icon on each row.

<details>
<summary>More details</summary>

Each row and each fact carries one of six ratings. The chip shows a word and an icon, so the rating never depends on
colour alone. Hover a chip for its meaning; the **Knowledge** tab prints them all.

| Code | Chip | Meaning |
| --- | --- | --- |
| **CONF** | Confirmed | Two or more independent sources agree, or numbers or an A-B comparison were shown. |
| **MEAS** | Measured | Seen in our own RulZ AI Trainer runs. |
| **DOC** | Documented | From the official model card or the trainer's documentation. |
| **REP** | Reported | One source says so. |
| **DISP** | Disputed | Sources disagree. The reason gives both sides. |
| **GUESS** | Guess | No evidence: a reasoned default. Treat it as a guess. |

Confirmed does not mean certain: it means more than one person saw it. Measured means measured on our runs and our
data, which may not match yours.

</details>

### Your runs

Under **Recommended settings** a **Your runs** section reads RulZ AI Trainer's run history, compares your earlier runs
of **this model and this subject** and names the best one. **Use this run's recipe** copies that run's settings into the
recommendation; nothing changes unless you click.

Needs a RulZ AI Trainer with run history. Blind votes need 4.17.0 or newer and the common likeness scale 4.75.0 or
newer (older trainers: runs are listed and ranked by marks and votes, without scores).

<details>
<summary>How the runs are compared, and what is copied</summary>

The subject is the trigger word, else the first dataset folder's name, compared in
lower case without spaces or punctuation, so "Elena Smith" and "elenasmith" are one subject. The first read can take a
few seconds on a big history; the rest of the page does not wait for it.

Runs of the same model but another subject are only counted ("3 runs of this model are of other subjects; they are not
compared"). Inside the group the runs are ordered by:

1. **your mark** from the Runs tab: Good, then OK, then no mark, then Bad (a Bad run is never the best);
2. **blind comparisons** (the trainer's Blind compare) between runs of this subject, once a run has at least two;
3. **combined likeness** on one common scale, only among runs scored the same way (same face model and body score);
4. the newer run first.

A run with nothing to go by (no mark, comparison or score) is still listed, last, and is never named the best.

The section names the best run and why ("Best: elena_v3 (marked Good)"), lists up to five runs, and each row of the
settings table gets a line such as "Your runs on this model: 3 runs; best (Good, combined 78) used 16."

**Use this run's recipe** lists every change first (current value -> the run's value). The optimizer, learning rate,
scheduler, rank, alpha, EMA, gradient clipping and the other optimizer and adapter settings travel together; one the run
did not record takes the trainer's default (marked **default**). RulZ AI Trainer then checks the resulting config, as
**Validate** does: if it refuses it, the reason shows and nothing changes; without a trainer, or when the check cannot
run, the recipe is used and marked **Not checked**. Steps, save and probe intervals, batch size and datasets stay as
recommended. Copied rows show a **Your run** chip, the exported YAML names the run in its first lines, and **Undo**
brings back the recommendation.

</details>

#### Hints from your runs of other people

The same section (0.46.0) shows settings that worked for others: values used by runs you marked **Good** for at least 2 other
people, more often than in runs you marked **Bad**, always with the counts. They come from your marks only and prove no
cause.

**Use this recipe** copies the settings of one of those runs. A dialog names the run first, and **Undo** takes it back.
People are told apart by trigger word and dataset folder names. Runs of several people at once are not used.

### Race a disputed setting

Where the sources disagree about a setting (**Disputed**) and one of them gives a concrete other value, the row gets
**Race these**. It writes one RulZ AI Trainer race config that trains your settings and the other values side by side.
The result shows on the Runs tab as a [Race verdict](Trainer-Optimizer-Run-Analysis#race-verdict).

The race needs likeness probes, and it costs more than one run: every row trains all the steps.

<details>
<summary>The rows, the cost and what cannot race</summary>

- **Rows:** your settings as row `current`, one row per side you tick, and a `twin` row identical to `current`.
- **The twin is the noise ruler:** two equal runs drift a few points apart, so a gap counts only when it is larger than
  the twin's and at least 4 points of mean combined likeness over the second half of the run.
- **Cost:** nothing is dropped early. The dialog shows rows x steps with the time and cost.
- **One race is one seed:** tick **Also run the second seed** (0.42.0) to save or queue both; steps, time and cost cover
  both. If only the first could be queued, **Queue seed 2 only** adds the other later.
- **Using the result:** when both seeds are done, the setting's row shows the result, and **Use this side** takes the
  winner's settings for the same person (**Undo** takes it back).
- **Save, Validate and Queue** work as for the normal config; **Queue on vast.ai** checks the race in the trainer first.

Some sides cannot race in one run, and the dialog says why:

- a side that changes settings a race shares
- automagic or Keel while LoRA Isolation is on (the trainer trains them as AdamW then)
- Prodigy

</details>

## 5. Export

Save the config, check it with RulZ AI Trainer, or queue it on this PC or on vast.ai.

<details>
<summary>More details</summary>

After you recommend, an **Export** panel appears. Give the config a **Job name** (letters, digits, `_`, `.` and `-`).
It starts as your trigger word plus the model id.

| Button | What it does |
| --- | --- |
| **Save YAML** | Writes `<export folder>/<job>.yaml`. Load it in the RulZ AI Trainer WebUI with **Config file** then **Load**. The file starts with comment lines naming this app, the trainer version, the model and the date. |
| **Validate** | Saves the file, then loads it with the trainer's own `TrainConfig.load(...).validate()`, run with the trainer's own Python, and shows the result. |
| **Queue locally** | Saves and validates, then adds the run to the trainer's queue (`output/_queue.json`) through the trainer's own queue code. If the job name is taken (a run with that name is waiting, running or has files), the run gets the next free name and the message says so. |
| **Queue on vast.ai** | Saves, then runs the trainer's `scripts/vast/rulz_fleet.py queue add` with your dataset folders, so the dataset is copied to the instance and the config's paths point at the copy. Needs your dataset folders to be filled in. When the config names other local files (a model, reference photos), it lists them and asks before it uploads them. |
| **Open RulZ AI Trainer** | Starts the trainer's `run_webui.bat` (or `run_webui.sh`), unless its WebUI already answers on port 7870. |

![Export: save, validate and queue](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/trainer-optimizer/screenshots/02-export.png)

Every button saves the file first. If a file with that name is already there and this page did not just write it, the
app asks **Replace?** first; **Cancel** keeps the old file. Under the buttons the app shows which trainer it found and its version, and the
vast.ai instances the trainer's fleet knows about (number, label, GPU, state).

**Time and cost estimate (0.28.0).** Under **Queue locally** a line says about how long the run will train; under
**Queue on vast.ai** it adds a cost range from the hourly prices of the fleet's instances. It is the median seconds per
step of your earlier runs of the same model (runs with the same resolution and batch size first, and the same place,
this PC or vast.ai, when there are any) times the step count. A second line says what it leaves out: model download and
loading are not counted, and a rented GPU may be faster or slower than your own. With no earlier run of the model it
says there is no estimate yet; it never makes one up. Not counted: runs from RulZ AI Trainer older than 4.10.0 (they
have no training clock) and race runs. Runs started with the model family on **Auto** count only when RulZ AI Trainer's
run history is available, because their saved config does not name the model.

</details>

### What must be running for a queue to start

Queueing only adds the run to a list: the trainer's WebUI (or the vast.ai fleet) has to be running to start it.

<details>
<summary>More details</summary>

Queueing only adds the run to a list. Something has to be running to start it.

| Queue | What starts the run |
| --- | --- |
| **Queue locally** | The **RulZ AI Trainer WebUI** must be running. It starts the next run when nothing else is running. Use **Open RulZ AI Trainer** if it is not open. |
| **Queue on vast.ai** | The run starts on the first idle instance, but only while something is watching: the **Fleet tab** of the trainer's WebUI, or `python scripts/vast/rulz_fleet.py daemon`. At least one instance must be set up in the trainer's fleet. See [Cloud and remote](RulzTrainer-Cloud-and-remote). |

If the trainer is not found, the app still saves the YAML and tells you to set the trainer folder in
[Settings](Trainer-Optimizer-Getting-Started#settings).

The Export panel appears only after **Recommend settings**. Change the model or scan other folders and the old
recommendation is dropped, so press **Recommend settings** again.

</details>

## Next

Train with RulZ AI Trainer, then read the result with [Run Analysis](Trainer-Optimizer-Run-Analysis). To ask an AI about
the recommendation, click **Ask an AI about this** under the table, see [Ask AI](Trainer-Optimizer-Ask-AI).
