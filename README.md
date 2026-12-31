# RulZ AI Trainer Optimizer

A local web app that helps you get a character LoRA right in **RulZ AI Trainer**. It does not train anything and needs
no GPU. It gives you starting settings with the reason for each, reads your finished runs to see what went wrong, and
can ask an AI assistant on your PC for a second opinion.

> **Status: not yet tested with a real training run.** The recommendations come from the knowledge base (see
> below), not from this app's own experiments. The export, queue and vast.ai steps are unit-tested against the trainer's
> code paths but have not been used on a real run. Treat the first results as a starting point and tell the app's author
> what you find.

![The settings table with a reason and a confidence for every row](docs/screenshots/01-recommend.png)

## What it does

1. **Recommend**: pick a model, point at your dataset folder(s), set what you want, and get a settings table. Every row
   has the value, why, a confidence chip and the sources.
2. **Runs**: read RulZ AI Trainer run folders, see likeness over steps and the best checkpoints, tick the flaws you see,
   and get a corrected next config.
3. **Ask AI**: send the knowledge for your model, the dataset summary, the recommendation and/or the run analysis to
   Claude Code, Codex, Grok Build or Antigravity (your choice) and read the answer.
4. **Knowledge**: browse the knowledge base per model, read-only, and see where it is thin (what is still a guess,
   only reported, disputed or old) so a test run can aim at it.
5. **Settings**: the RulZ AI Trainer folder, the default AI helper, export folder, extra run folders. The look (dark
   or light) is the sun / moon button at the top right.

<details>
<summary>More about Recommend and Runs</summary>

**Recommend**

- **Confidence:** the chip is a word such as Confirmed or Guess, never a code.
- **Scan:** the dataset folders are scanned recursively; hidden folders are skipped.
- **Saved people:** pressing *Recommend settings* saves the person (folders, trigger word, model and goals) in
  `people.json` beside `settings.json`. Pick them later to clear the page, fill it for them and scan their folders again.
  You can rename or delete an entry; that never touches your photos. The list stays on this PC and is not sent to Ask AI.
- **Ready to train?** after a scan sums up every check on the page: *Fix first*, *Worth a look* or *Nothing found*. It
  names each check that was not run, is running or is out of date. It blocks nothing.
- **Caption checks** after a scan warn about captions that lack the trigger word, are very short or very long, or
  describe fixed traits such as hair or eye colour, with a *Show files* list of the file names.
- **Time and cost:** under *Queue locally* and *Queue on vast.ai* a line says how long the run will train (and, on
  vast.ai, about what it costs), worked out from your own earlier runs of the same model. With no earlier run it says
  so; it is never made up. It reads the training clock of runs from RulZ AI Trainer 4.10.0 or newer.
- **Early stop:** with likeness probes on, the recommendation also sets `likeness_patience` to 5, the trainer's own early
  stop (it stops the run after five probes without a new best); every recent RulZ AI Trainer has it.
- **Dataset check:** under the scan, the trainer's own check shows how many photos are headshots, waist-up and full body,
  its warnings and the matching dataset rules; you can start that check from here (see [Dataset check](#dataset-check)).
- **Race these** is offered for a setting rated **Disputed** that has known alternatives (see
  [Race a disputed setting](#race-a-disputed-setting)).

**Runs**

- The best checkpoint by face, body and combined likeness, with its probe images, and the samples of any step.
- The flaws the numbers show, including out-of-memory errors in the log.
- **Copy to ComfyUI** puts a best checkpoint into your ComfyUI loras folder under a clear name (needs RulZ AI Trainer
  4.14.0 or newer).

</details>

## The new look (preview)

0.39.0 brings a preview of the new RulZ look. Click **Try the new UI** at the top right to switch, and
**Settings > Appearance > Back to the old UI** to go back. The old look stays the default. The page is not reloaded, so
your recommendation, the open run, your ticks and a question that is still waiting for its answer stay as they are.

![Recommend in the new look](docs/screenshots/08-new-look.png)

- **A rail on the left** with Recommend, Runs, Ask AI and Knowledge, and Settings and the light / dark button at its
  foot. On a phone it becomes a bar at the bottom.
- **Recent runs**: the last five runs you opened, one click away.
- **A running card** while the page is waiting for something (a folder scan, a dataset check, an AI question, a queue),
  and a **trainer card** that says whether RulZ AI Trainer is found and its WebUI is running.
- **Recommend** in two columns on a wide window: what you fill in at the left, the result at the right with Export at
  the top.
- **Runs** in three views, **Overview**, **Samples** and **Fix it**, with your mark and **Find runs** in the header.
- **Knowledge** with an *On this page* list on a wide window.
- **Page size** (75 to 110 %, 90 % at first) in Settings, kept per browser.

The new look's icons are from [Lucide](https://lucide.dev) (ISC license, see `THIRD_PARTY_NOTICES.md`).

## Install and run

![The same settings table in the light look](docs/screenshots/06-light.png)

You need Python 3.11 or newer.

- **Windows**: double-click `start-windows.bat`. The first start makes a virtual environment and installs the
  dependencies (`nicegui`, `pyyaml`, `pillow` and, for the tray icon, `pystray`).
- **Linux / WSL**: `./start-linux.sh`.

The app opens in your browser at `http://localhost:8775`. Starting it twice opens the running one. Options: `--port`,
`--host`, `--no-browser`.

<details>
<summary>The tray icon, the console window and a busy port</summary>

On Windows the app runs with an icon in the notification area (system tray) and no console window.

- Right-click the icon for **Open in browser**, **Open log** and **Quit**. Quit asks first while an AI helper question or
  a queued run is still being sent. It never ends a RulZ AI Trainer you opened from here.
- The log is `logs\optimizer.log`.
- To run it in a console window as before (closing the window stops it), start it with `start-windows.bat --console` (or
  set `RULZ_CONSOLE=1`); in the launcher, turn on **Show console window**.

If another program is using the port:

- **With the tray icon** the app does not start and says so ("Port N is in use by another program." in an error box and
  in `logs\optimizer.log`). Free the port or start the app on another one.
- **In a console window** (`--console`, or Linux) it picks the next free port and prints it in the console.

</details>

Security: by default the app listens on `127.0.0.1` only and answers only requests addressed to `localhost`,
`127.0.0.1` or `[::1]`, so a web page cannot reach it through a look-alike host name (DNS rebinding). With `--host`
(or `host` in the settings file) set to a network address that check is off and anyone who can reach the port can use the app.

Under Settings, give the folder of your RulZ AI Trainer install. If the trainer sits next to this app (as in the RulZ AI
Tools suite) it is found by itself.

## Export, queue and vast.ai

![Export panel: save the YAML, validate it, queue it](docs/screenshots/02-export.png)

After you press **Recommend settings**, the Export panel writes a RulZ AI Trainer config YAML and offers:

| Button | What it does |
| --- | --- |
| **Save YAML** | Writes `<export folder>/<job>.yaml`. Load it in the trainer WebUI with *Config file* -> Load. The default folder is the trainer's `configs` folder. If that file already exists, Save asks before replacing it (the default job name repeats, and a config you made by hand may sit there). |
| **Validate** | Loads the file with the trainer's own `TrainConfig.load(...).validate()`, run with the trainer's own Python. |
| **Queue locally** | Validates, then adds the run to the trainer's queue (`output/_queue.json`) through the trainer's own `TrainQueue`. A job name that is waiting, running or already has a run's files gets the next free name (`<job>_001`), and the message says so; a trainer older than 4.140.0 refuses it instead. **The queue only advances while the RulZ AI Trainer WebUI is running**, so open it with *Open RulZ AI Trainer*. |
| **Queue on vast.ai** | Runs the trainer's `scripts/vast/rulz_fleet.py queue add` with your dataset folders as `--push`, so the dataset is copied to the instance and the config's paths point at the copy. If the config names other local files, the app lists them and asks before uploading them. The run starts on the first idle instance, but only while something is watching: the WebUI's Fleet tab, or `python scripts/vast/rulz_fleet.py daemon`. The instances the fleet knows are listed under the buttons. |
| **Open RulZ AI Trainer** | Starts `run_webui.bat` / `run_webui.sh` unless the WebUI already answers on port 7870. |

This app writes the config YAML itself (flat trainer keys, written to a temporary file and moved into place). It
does not touch anything else of the trainer's by hand: validating and queueing run the trainer's own code with the
trainer's own Python (`TrainConfig`, `TrainQueue`, `rulz_fleet.py`), so the queue and fleet formats stay the trainer's.
The same panel appears for the corrected config on the Runs tab.

Under **Queue locally** and **Queue on vast.ai** the panel shows a time estimate from your own earlier runs of the same
model; for vast.ai it adds a cost range.

<details>
<summary>How the estimate is made</summary>

- **Time:** the median seconds per step of your earlier runs of the same model (runs of the same resolution and batch size
  when there are any) times the number of steps.
- **Cost:** the hourly prices of the instances the fleet knows.
- **Left out:** model download and loading are not counted, and a rented GPU may be slower or faster than your own. A
  second line under the estimate says so.
- **Runs not counted:** runs made with RulZ AI Trainer older than 4.10.0 (no training clock), race runs, and runs started
  with the model family on **Auto** when RulZ AI Trainer's run history is not available. With the history those count
  too, and the estimate is refreshed when the history has been read.

</details>

If you give a **base config** (an earlier `config.yaml`), its model and hardware settings (model paths, quantisation,
block swap, attention, devices) are kept and the recommendation overlays the training settings only.

## Runs

![Likeness over steps for a finished run](docs/screenshots/03-runs.png)

The Runs tab searches the trainer's `output` folder, downloaded vast.ai runs (the download folder chosen on the
trainer's Fleet page, else `~/.rulz_vast/runs`, one folder per instance) and any folder you add. Pick a run to see:

- a line chart of face, body and combined likeness against step,
- the best checkpoint for each, with the probe images saved near that step (click one to enlarge) and
  **Copy to ComfyUI** (see below),
- the **best usable step**: the highest combined score with no copied photo, no lost body and a passed prompt check. When
  it is not the best scoring step, it says why, and what went wrong later. **Copy usable step to ComfyUI** copies its
  checkpoint. A check the trainer did not make is named, never counted as passed. Overfit scores and sharpness are notes
  only. A run that held photos out also shows where learning on them peaked,
- the run's **samples**: pick a step, newest first; the best checkpoint's step is marked,
- what the numbers show (for example peaked early, lost framing, collapsed learning rate). `memorized` also uses the
  held-out photos: when the gap to them grew 15 points or more, it names the region (face, hair, clothes ...).
  **Photos behind this** lists the training photos it copied (see below),
- a list of flaws to tick when you see them in the images (plastic skin, identity bleed ...). The ticks are saved to
  `flaws.json` beside `settings.json` as you click and come back when you open the run again. Tick **I have looked at
  this run** when you are done: only then does a flaw you did not tick count as not there. If the run trains on after
  that, the box is empty again,
- proposed fixes with their confidence, each with a checkbox, and **Export the next config** for the ticked ones. When
  two fixes change the same setting, the second is shown indented under the first as an alternative, unticked;
  ticking one unticks the other. When the run went wrong after its best usable step, a shorter run is offered too,
  unticked, unless a ticked fix already changes the learning rate or schedule. The job name starts as `<job>_v2` (`_v3` for a run that already ends in `_v2`),
- **Did the fix work?** for a run whose config was exported from this tab (see below),
- a **Live check** for a run that is not finished (see below),
- **Your mark** (Good, OK or Bad) in the run's header, with **Clear**: your own verdict on the run. A click saves at once
  to `marks.json` beside `settings.json`; it stays on this PC. The Recommend tab uses the marks to pick your best run.
  If the mark cannot be saved, a small line says why and the old mark stays.

![Samples of one step, with the best checkpoint's step marked](docs/screenshots/07-samples.png)

<details>
<summary>Photos behind this</summary>

Under a `memorized` finding, the photos the probes above the copy limit came closest to, each with the steps, whether the
trainer listed it as a near-duplicate, and its per-image loss result when the run has one.

- **Where the picture comes from:** only folders you scanned, saved or gave. If the run's folder is not among them, or the
  run was made elsewhere, the page says why there is no picture and asks for the folder. That answer is kept in
  `photo_folders.json` beside `settings.json`.
- **Folder names that say nothing**, such as `images` or `10_woman`, are never matched by name, so another person's photo is
  not shown.
- **Not read:** network and device paths (`\\server\share`).
- Nothing in your folders is changed, and no picture is sent anywhere.

</details>

<details>
<summary>Copy to ComfyUI</summary>

**Copy to ComfyUI**, next to each best checkpoint file, copies it into the ComfyUI loras folder, in a sub-folder named for
the model, as:

`<job>_step<step>_<face|body|combined>.safetensors`

- It asks before replacing a different file of the same name (*Keep both*, *Replace* or *Cancel*) and does nothing when
  the same file is already there.
- The folder is the one set in RulZ AI Trainer, else the one the RulZ ComfyUI Launcher knows.
- The copy runs the trainer's own code, so it needs RulZ AI Trainer 4.14.0 or newer.

</details>

### Did the fix work?

When you open a run that was trained from a config exported on the Runs tab, a section under its chart compares it with
the run it was made from: **Better**, **Worse** or **Too close to call**.

<details>
<summary>How it compares the two runs</summary>

**The log.** Every time you save, validate or queue a next config from the Runs tab, the app adds one line to
`exports.jsonl`, beside `settings.json`: the new job name, the run it was made from, the fixes you ticked and the config
file. If the log cannot be written, the export still succeeds and a small line says so.

A run with no log line shows no section. A job name used twice is told apart by the time, the model and the changed
settings; when these do not fit, a line says so.

**The parent run** is the folder in the log, else a folder you found under **Find runs** with that name. If it cannot be
found, the section says which job it was made from and asks you to add its folder under **Find runs**.

**What it shows:**

- a verdict,
- a Before / After / Change table for face, body, combined likeness and the best step,
- each flaw as **Gone**, **Still there**, **New**, **Not reviewed** or **Cannot be judged**, with where that comes from
  (your ticks or the numbers), and your mark of both runs. A flaw found by a score is only called gone when the new run
  measured the same score,
- the fixes applied in words, and the settings that differ (40 rows at most).

**The verdict** says **Better** or **Worse** when the best combined likeness moved by 4 points or more (more when the
probes disagree with each other by more than that), and **Too close to call** below that. It says so when a run has too
few probes or the two scores are on different scales. A run that is still going is compared as it is so far.

To see both runs' likeness on one chart, open them on RulZ AI Trainer's Previous Runs page.

</details>

### Live check

A run that is not finished gets a **Live check** section above its chart: how old its newest data is, and warnings when
something goes wrong. These are warnings only: stopping a run stays in RulZ AI Trainer's Monitor and Fleet pages.

<details>
<summary>What it warns about</summary>

Each line has a word (Warning or Problem) and an icon. There are four warnings:

- likeness peaked and is now falling,
- a loss that is not a number (NaN or infinite),
- an out-of-memory error,
- a collapsed Automagic learning rate.

The view re-reads the run every minute and updates only this section, so the flaws and fixes you have ticked stay;
**Reload run** re-opens the run in full. When the run is seen finished it says so and stops checking. A run on vast.ai is
only as fresh as its last pull to this PC.

</details>

Only images inside a run folder the app has found are ever served to the browser.

## Your runs on the Recommend tab

Under **Recommended settings** a **Your runs** section compares your earlier runs of **this model and this subject** and
names the best one. The first read of the trainer's run history can take a few seconds on a big history; the rest of the
page does not wait for it.

It needs a RulZ AI Trainer with run history. The blind votes need RulZ AI Trainer 4.17.0 or newer, and the likeness
scores on one common scale need 4.75.0 or newer; with an older trainer your runs are still listed and ranked by your
marks (and votes where there are any), without scores. With no trainer folder set, or a history that cannot be read, the
section says so in one line.

<details>
<summary>How your runs are grouped and ranked</summary>

**The subject** is the trigger word, else the first dataset folder's name, compared in lower case with spaces and
punctuation left out, so "Elena Smith" and "elenasmith" are one subject.

**Other subjects:** runs of the model that are of other subjects are counted ("3 runs of this model are of other subjects; they are not compared") and never compared: not by mark, vote or
score. Inside the group the order is:

1. your mark: Good, then OK, then no mark, then Bad (a Bad run is never the best),
2. the blind comparisons (the trainer's Blind compare), only those between runs of this subject, and only once a run has
   at least two; the share of comparisons won counts, a tie as a half,
3. the combined likeness on one common scale, only among runs scored the same way (same face model, same body score,
   face only or face and body), so two scores are never compared that are not comparable,
4. the newer run first.

A run with nothing to go by yet (no mark, no comparison, no score) is still listed, after the others, but is never named
the best. A mark given on the Runs tab to a run folder without a run id stays with that run: running the same job name
again in the same folder does not pass the mark on to the new run, and marking the new run keeps the first run's mark.

The section names the best run and why ("Best: elena_v3 (marked Good)") and lists up to five runs with their mark and
votes. It shows no scores in that list. Each row of the settings table also gets a muted line, such as "Your runs on
this model: 3 runs; best (Good, combined 78) used 16.", or "... used the same value.".

</details>

**Use this run's recipe** (shown when the best run recorded its training settings) copies that run's optimizer and adapter
settings into the recommendation. It asks first, and **Undo** brings back the recommendation from before.

<details>
<summary>What the recipe copies, and how it is checked</summary>

**The list.** The dialog shows each setting as current value -> the run's value. The settings travel together or not at
all: optimizer, learning rate, scheduler, rank, alpha, LoKr factor, weight average (EMA), gradient clipping and the other
optimizer and adapter settings of the run (the full list is `COPYABLE` in `rulz_optimizer/yourruns.py`).

**What is missing.** A setting of that set the run did not record takes RulZ AI Trainer's default and is marked
**default** in the list, so none of the recommendation's own optimizer and adapter choices is left mixed in with the
run's.

**What stays.** Steps, the save and probe intervals, the batch size and the datasets stay as recommended.

**The check.** Before the recipe is used, RulZ AI Trainer checks the resulting config (as **Validate** does); if it
refuses it, the reason shows in the dialog and nothing changes. Without a trainer folder, or when the trainer could not
run the check, the recipe is used unchecked and the section says so.

**Afterwards.** The copied rows show a **Your run** chip instead of a confidence rating, with the run's name in its
tooltip and why-text, and the exported YAML says in its first lines which values came from which run. The Ask AI context
names the run for those rows. This is advice you choose to follow: the recommendation never changes unless you click, and
pressing **Recommend settings** again starts clean.

</details>

### Hints from your runs of other people

Under **Your runs**, the app also looks at runs of the same model you marked **Good** or **Bad** for *other* people. It shows a
value when Good runs of at least 2 other people used it, and a larger share of people in Good runs than in Bad ones. It
always gives the counts. These are your marks only, no proof of cause, and nothing changes unless you click.

**Use this recipe** copies the settings of one of those runs, after a dialog that names the run, with **Undo**. The
exported YAML says the values come from a run of another person, without that run's name.

<details>
<summary>How people are told apart</summary>

- By trigger word and dataset folder names. Each person counts once, however many runs they have.
- A placeholder trigger such as `ohwx`, or a folder such as `images`, names nobody. Two people who share one stay two, also
  in **Your runs**.
- A run trained on several people at once is not used, and the section says how many were left out, as it does for marked
  runs without saved settings.
- Learning rate is compared only among runs with the same optimizer, rank and alpha only within the same LoRA type.

</details>

## Race a disputed setting

Where the sources disagree about a setting (rated **Disputed**) and give a concrete value for the other side, the row
gets **Race these**: one RulZ AI Trainer race config that trains your settings next to each other side you tick. The race
needs likeness probes (face and/or body references).

<details>
<summary>How a race works and how to read it</summary>

**The rows:**

- `current`: the recommendation as it stands,
- one row per side you tick,
- `twin`: identical to `current`. The twin is the noise ruler: two equal runs drift apart by a few points, so only a gap
  larger than that, and at least 4 points of mean combined likeness over the second half of the run, counts.

**The cost.** Every row trains all the steps (nothing is dropped early), so the dialog shows rows x steps and the time and
cost for that.

**Seeds.** One race is one seed, which is weak evidence, so tick **Also run the second seed**: both seeds (42 and 1234) are
saved or queued, and steps, time and cost cover both. If only the first could be queued, **Queue seed 2 only** adds the
other one later; it is still there after a restart, for 14 days.

**Saving and queueing.** Save, Validate and Queue work as on the page, and RulZ AI Trainer checks the race before it is
queued.

**The result.** On the Runs tab a race run gets a **Race verdict** card: each row's mean, its gap to `current`, the ruler,
and ahead / behind / too close to call; it never names a winner when the gap is too small.

**Both seeds.** When both seeds are found, a **Both seeds** card gives one answer per row: ahead or behind only when both
seeds agree, else too close to call or *seeds disagree*. It is preliminary until both runs trained to the end. The two runs
must use the same person's folders and the same settings.

**Using it.** The result is kept in `races.json` beside `settings.json` (it stays on this PC), and the raced setting on the
Recommend tab shows it: *Your race on this person (2 seeds): ...*. With a winner for the same person, **Use this side** sets
only the settings that side changes, after RulZ AI Trainer checked the config, and **Undo** takes it back.

**Sides that cannot race in one run** (the dialog says why):

- a side that would change settings a race shares (race those as two runs),
- automagic or Keel while LoRA Isolation is on (the trainer trains them as AdamW then; turn Isolation off),
- Prodigy (prodigyplus cannot race).

</details>

## Dataset check

The Recommend tab shows RulZ AI Trainer's own dataset check for each dataset folder: how many photos are headshots,
waist-up and full body, its warnings (near-duplicates, faces too small or cut off, and so on) and the knowledge's
dataset rules that apply (few close-ups, one framing only, no distant shots). It needs RulZ AI Trainer 4.18.0 or newer.

It reads the check the trainer saved in the dataset's `.rulz_cache` folder and says when the photos changed since. **Run
the trainer's dataset check** runs it the way the trainer's Dataset page does:

- on the CPU (never the GPU), which can take many minutes,
- writing `.rulz_cache` inside the dataset folder,
- downloading the face and pose detector models the first time.

## Ask AI to look at your samples

On the Runs tab, under the flaws you tick, **Ask AI to look at these samples** sends up to 6 probe or sample images of
one step to the AI helper you choose and asks which flaws from the list it sees.

**The images leave this PC.** Every time, a dialog first shows exactly which images and which company's servers they go
to; nothing happens until you press Send, and nothing is remembered.

<details>
<summary>What is sent, and what comes back</summary>

- **Sent:** the images, re-saved without their metadata and at most 1024 px. No file paths, run names, prompts or trigger
  words are sent.
- **Back:** a list of suggested flaws, each with the images and a reason; they are ticked only when you press **Add to my
  ticks**.
- **No answer:** if the AI declines to judge the images (for example because they show nudity) or answers in another form,
  the tab says so: that never means no flaws.
- All four helpers (Claude Code, Codex, Grok Build, Antigravity) read images in their read-only mode.

</details>

## Ask AI

![The Ask AI tab](docs/screenshots/04-ask-ai.png)

Pick Claude Code, Codex, Grok Build or Antigravity (`agy`) and optionally a model. The app writes a context file
(`advisor_context.md`: the model's knowledge with confidence ratings, your dataset summary, the recommendation, the run
analysis) into a fresh temporary folder, runs the CLI there **read-only**, and shows the answer, the command that ran
and how long it took:

| Provider | Command |
| --- | --- |
| Claude Code | `claude -p "<instruction>" --permission-mode plan --output-format text` |
| Codex | `codex exec --sandbox read-only --skip-git-repo-check "<instruction>"` |
| Grok Build | `grok -p "<instruction>" --permission-mode plan --output-format plain` |
| Antigravity | `agy -p "<instruction>" --mode plan --output-format text` |

Setup: install the CLI and sign in once (`claude`, `codex login`, `grok` or `agy` in a terminal). If a CLI is missing,
not signed in or out of quota, the tab says so.

**What it sees.** The AI gets only the context file, which goes to the company behind the CLI. Preview it under *Context
that will be sent*.

- Folder paths are left out: a dataset folder is sent as "(local folder)", and a file in a warning by its name only.
- `<trigger>` replaces your trigger word and the names of your dataset folders, also inside prompts and job names.
- Your question is sent as you type it, so leave names out of it.

The AI's answer is advice, not an order.

## Where the knowledge comes from, and how far to trust it

![The knowledge base with its confidence ratings](docs/screenshots/05-knowledge.png)

The knowledge base (`knowledge/`, plain YAML) is built from community training reports, official model cards, the
trainer's documentation and our own measured runs. It names the place, the month, how many people agreed and the kind of
evidence for each fact, and carries no names or dataset details. Each setting has a confidence:

| Chip | Meaning |
| --- | --- |
| **Confirmed** (green) | Two or more independent sources agree, or numbers / an A-B comparison were shown. |
| **Measured** | Measured in our own RulZ AI Trainer runs. |
| **Documented** | From the official model card or the trainer's documentation. |
| **Reported** (amber) | One source says so. |
| **Disputed** (red) | Sources disagree; the reason gives both sides. |
| **Guess** (faint, dashed) | No evidence: a reasoned default. Treat it as a guess. |

Each chip also has an icon and a tooltip, so no rating depends on colour alone. Settings that come from the trainer's own
setup wizard name it as their source. The Knowledge tab also lists the dataset rules (advice on the dataset itself) and
any problems found in the knowledge files when they were loaded.

The Knowledge tab's **Where the knowledge is thin** section shows, for the model you picked, how many settings are still
a Guess, only Reported or Disputed, how many sources are more than six months old and how many questions are open, with
a plain line for each, plus one table of all models (Guess, Reported, Disputed, Measured, newest source) with the
thinnest first. Aim a test run at the gaps that teach most.

The knowledge changes with the models. The Knowledge tab shows exactly what the recommendation used.

<details>
<summary>Community training logs (0.35.0)</summary>

The knowledge was checked against a large set of the training community's
Discord logs (AI Toolkit, OneTrainer and banodoco, to December 2026) for character LoRAs and full fine-tunes on every
model, and follows RulZ AI Trainer 4.147.0 and 4.148.0:

- **Ideogram 4.6** has its own recipe now: rank 128, plain AdamW at 1e-5 (adamw8bit under 22 GB), 1024 px, 4000 to
  7000 steps, after the community's best real-person runs and Ideogram's own recipe (AdamW8bit at 1e-4 burnt a
  character quickly).
- **Z-Image Base** trains at 2e-4 (Turbo keeps 1e-4) and about 100 steps per photo: many trainers found 1e-4 never
  locked a face on Base.
- **FLUX.2 Klein**: LoRA or LoKr 4 is now Disputed, with a race row for LoKr 4. **Qwen-Image 2.1**: the size-based
  timestep shift is Disputed (two A/Bs favoured no shift), with a race row. **LTX-2.3** trains for 1000 to 3000
  steps.
- **MiniMax H3**: Ref2VA learned a face far better than FL2VA from the same data, so its comparison is Confirmed.
  Photos teach the face and clips the voice.
- New facts on every model (close-ups for marks and tattoos, no flip, abrupt overcooking) and on full fine-tunes
  (plain bf16 weights lose small updates; fine-tune rates far below a LoRA's, FLUX.2 Klein at 1e-6 to 2e-6; extracted
  LoRAs lose detail on a large fine-tune). The AI helper reads them.

Every new value is a community report, not measured here: the chips say so.

</details>

<details>
<summary>Alpha and learning rate (0.3.6)</summary>

A plain LoRA's update is scaled by alpha / rank, so alpha only changes the
effective learning rate. RulZ AI Trainer keeps alpha = rank (scale 1). OneTrainer's presets use rank 16, alpha 1 and
3e-4, which acts like 3e-4 x 1/16 = 1.9e-5 at alpha = rank.

A knowledge entry that quotes a rate from a source trained
at another alpha and rank can say so with `source_alpha` and `source_rank` next to its `learning_rate` value; the
loader converts it to alpha = rank (rate x alpha / rank) before it is used and the reason says so. Entries without them
are used as written.

On the Runs tab, a LoRA run whose alpha differs from its rank shows its rate at alpha = rank, with
a warning when that is more than 3x above or below the recommendation for its model. Full fine-tunes, LoKr / OFT and the
Automagic, Keel and Hull optimizers (which set their own rate) are skipped. Alpha-only-scales-the-rate is a community
view (OneTrainer Discord, 2026-11), not something measured here.

</details>

<details>
<summary>Scale LR to alpha = rank (0.3.8)</summary>

RulZ AI Trainer 3.48.0 has an opt-in `lr_alpha_scale` setting that trains at the
entered rate x rank / alpha, so the entered rate is the rate at alpha = rank. For a run with it on (and applying), the Runs
tab treats the entered rate as the alpha = rank equivalent and says it was scaled and what it trained at. The key is in the
trainer key list with default off. The Optimizer never turns it on in a recommendation.

</details>

## Limits

- Never tested with a real training run. Nothing here has been checked against a finished LoRA you were happy with.
- The recommendation is a starting point for **one person's character LoRA**, not a universal recipe.
- Run analysis reads the files the trainer writes; a run from a much older trainer may show less.
- The Queue buttons need a RulZ AI Trainer install on this PC; vast.ai also needs the fleet set up in the trainer.
- Settings are saved in `%APPDATA%\RulZ-AI-Trainer-Optimizer\settings.json` (Windows) or
  `~/.config/rulz-ai-trainer-optimizer/settings.json`.

## License

MIT, except the RulZ name and logo (see `LOGO-NOTICE.md`). The new look's icons are Lucide's (ISC): see
`THIRD_PARTY_NOTICES.md`.
