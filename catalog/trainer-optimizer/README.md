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
   has the value, why, a confidence chip (a word such as Confirmed or Guess, never a code) and the sources. The dataset
   folders are scanned recursively; hidden folders are skipped. After a scan, **caption checks** warn about captions
   that lack the trigger word, are very short or very long, or describe fixed traits such as hair or eye colour, with a
   *Show files* list of the file names. Under *Queue locally* and *Queue on vast.ai* a line says how long the run will
   train (and, on vast.ai, about what it costs), worked out from your own earlier runs of the same model. With no
   earlier run it says so; it is never made up. It reads the training clock of runs from RulZ AI Trainer 4.10.0 or newer.
   With likeness probes on, the recommendation also sets `likeness_patience` to 5, the trainer's own early stop (it stops
   the run after five probes without a new best); every recent RulZ AI Trainer has it.
2. **Runs**: read RulZ AI Trainer run folders, see likeness over steps, the best checkpoint by face, body and combined
   with its probe images, the samples of any step, the flaws the numbers show (including out-of-memory errors in the
   log), tick the flaws you see in the images, and get a corrected next config. **Copy to ComfyUI** puts a best
   checkpoint into your ComfyUI loras folder under a clear name (needs RulZ AI Trainer 4.14.0 or newer).
3. **Ask AI**: send the knowledge for your model, the dataset summary, the recommendation and/or the run analysis to
   Claude Code, Codex, Grok Build or Antigravity (your choice) and read the answer.
4. **Knowledge**: browse the knowledge base per model, read-only, and see where it is thin (what is still a guess,
   only reported, disputed or old) so a test run can aim at it.
5. **Settings**: the RulZ AI Trainer folder, the default AI helper, export folder, extra run folders. The look (dark
   or light) is the sun / moon button at the top right.

## Install and run

![The same settings table in the light look](docs/screenshots/06-light.png)

You need Python 3.10 or newer.

- **Windows**: double-click `start-windows.bat`. The first start makes a virtual environment and installs the
  dependencies (`nicegui`, `pyyaml`, `pillow`).
- **Linux / WSL**: `./start-linux.sh`.

The app opens in your browser at `http://localhost:8775` (in a console window, the next free port if that one is busy). Options:
`--port`, `--host`, `--no-browser`. Starting it twice opens the running one. If another program is using the port: with
the tray icon the app does not start and says so ("Port N is in use by another program." in an error box and in
`logs\optimizer.log`), so free the port or start it on another one; in a console window (`--console`) it picks the next
free port and prints it in the console.

On Windows the app runs with an icon in the notification area (system tray) and no console window. Right-click the icon
for **Open in browser**, **Open log** and **Quit**; Quit asks first while an AI helper question or a queued run is still being
sent. The log is `logs\optimizer.log`. To run it in a console window as before (closing the window stops it), start it with
`start-windows.bat --console` (or set `RULZ_CONSOLE=1`); in the launcher, turn on **Show console window**.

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
| **Queue locally** | Validates, then adds the run to the trainer's queue (`output/_queue.json`) through the trainer's own `TrainQueue`. **The queue only advances while the RulZ AI Trainer WebUI is running**, so open it with *Open RulZ AI Trainer*. |
| **Queue on vast.ai** | Runs the trainer's `scripts/vast/rulz_fleet.py queue add` with your dataset folders as `--push`, so the dataset is copied to the instance and the config's paths point at the copy. The run starts on the first idle instance, but only while something is watching: the WebUI's Fleet tab, or `python scripts/vast/rulz_fleet.py daemon`. The instances the fleet knows are listed under the buttons. |
| **Open RulZ AI Trainer** | Starts `run_webui.bat` / `run_webui.sh` unless the WebUI already answers on port 7870. |

This app writes the config YAML itself (flat trainer keys, written to a temporary file and moved into place). It
does not touch anything else of the trainer's by hand: validating and queueing run the trainer's own code with the
trainer's own Python (`TrainConfig`, `TrainQueue`, `rulz_fleet.py`), so the queue and fleet formats stay the trainer's.
The same panel appears for the corrected config on the Runs tab.

Under **Queue locally** and **Queue on vast.ai** the panel shows the time estimate: the median seconds per step of your
earlier runs of the same model (runs of the same resolution and batch size when there are any) times the number of steps.
For vast.ai it adds a cost range from the hourly prices of the instances the fleet knows. A second line under it says
what it leaves out (model download and loading are not counted, and a rented GPU may be slower or faster than your own).
Not counted: runs made with RulZ AI Trainer older than 4.10.0 (no training clock), race runs, and runs started with the
model family on **Auto** when RulZ AI Trainer's run history is not available. With the history, runs started with the
model family on **Auto** count too, and the estimate is refreshed when the history has been read.

If you give a **base config** (an earlier `config.yaml`), its model and hardware settings (model paths, quantisation,
block swap, attention, devices) are kept and the recommendation overlays the training settings only.

## Runs

![Likeness over steps for a finished run](docs/screenshots/03-runs.png)

The Runs tab searches the trainer's `output` folder, pulled vast.ai runs (`~/.rulz_vast/runs`,
`~/.rulz_vast/fleet/runs`) and any folder you add. Pick a run to see:

- a line chart of face, body and combined likeness against step,
- the best checkpoint for each, with the probe images saved near that step (click one to enlarge). Next to each best
  checkpoint file, **Copy to ComfyUI** copies it into the ComfyUI loras folder as `<job>_step<step>_<face|body|combined>
  .safetensors`, in a sub-folder named for the model. It asks before replacing a different file of the same name (*Keep
  both*, *Replace* or *Cancel*) and does nothing when the same file is already there. The folder is the one set in RulZ AI
  Trainer, else the one the RulZ ComfyUI Launcher knows. The copy runs the trainer's own code, so it needs RulZ AI Trainer
  4.14.0 or newer,
- the run's **samples**: pick a step, newest first; the best checkpoint's step is marked,
- what the numbers show (for example peaked early, lost framing, collapsed learning rate),
- a list of flaws to tick when you see them in the images (plastic skin, identity bleed ...),
- proposed fixes with their confidence, each with a checkbox, and **Export the next config** for the ticked ones. When
  two fixes change the same setting, the second is shown indented under the first as an alternative, unticked;
  ticking one unticks the other. The job name starts as `<job>_v2` (`_v3` for a run that already ends in `_v2`),
- **Did the fix work?** for a run whose config was exported from this tab (see below),
- a **Live check** for a run that is not finished (see below),
- **Your mark** (Good, OK or Bad) in the run's header, with **Clear**: your own verdict on the run. A click saves at once
  to `marks.json` beside `settings.json`; it stays on this PC. The Recommend tab uses the marks to pick your best run.
  If the mark cannot be saved, a small line says why and the old mark stays.

![Samples of one step, with the best checkpoint's step marked](docs/screenshots/07-samples.png)

### Did the fix work?

Every time you save, validate or queue a next config from the Runs tab, the app adds one line to `exports.jsonl`, beside
`settings.json`: the new job name, the run it was made from, the fixes you ticked and the config file. When you later
open the run with that job name, a **Did the fix work?** section sits under its chart. It finds the parent run (the
folder in the log, else a folder you found under **Find runs** with that name) and shows a verdict, a Before / After /
Change table for face, body, combined likeness and the best step, the fixes applied in words, and the settings that
differ (40 rows at most). The verdict says **Better** or **Worse** when the best combined likeness moved by 4 points
or more (more when the probes disagree with each other by more than that), **Too close to call** below that, and says
so when a run has too few probes or the two scores are on different scales. A run that is still going is compared as it
is so far. If the parent's folder cannot be found, the section says which job it was made from and asks you to add its
folder under **Find runs**. A run with no log line shows no section. If the log cannot be written, the export still
succeeds and a small line says so. To see both runs' likeness on one chart, open them on RulZ AI Trainer's Previous Runs
page.

### Live check

A run that is not finished gets a **Live check** section above its chart: how old its newest data is, and warning
lines, each with a word (Warning or Problem) and an icon. There are four warnings: likeness peaked and is now falling,
a loss that is not a number (NaN or infinite), an out-of-memory error, and a collapsed Automagic learning rate. The view
re-reads the run every minute and updates only this section, so the flaws and fixes you have ticked stay; **Reload run**
re-opens the run in full. When the run is seen finished it says so and stops checking. These are warnings only: stopping
a run stays in RulZ AI Trainer's Monitor and Fleet pages. A run on vast.ai is only as fresh as its last pull to this PC.

Only images inside a run folder the app has found are ever served to the browser.

## Your runs on the Recommend tab

Under **Recommended settings** a **Your runs** section reads RulZ AI Trainer's run history (the first read can take a few
seconds on a big history; the rest of the page does not wait for it) and compares your earlier runs of **this model and
this subject** (the trigger word, else the first dataset folder's name, compared in lower case with spaces and
punctuation left out, so "Elena Smith" and "elenasmith" are one subject). Runs of the model that are of other subjects are
counted ("3 runs of this model are of other subjects; they are not compared") and never compared: not by mark, vote or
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

**Use this run's recipe** (shown when the best run recorded its training settings) asks first and lists each setting as
current value -> the run's value. The settings travel together or not at all: optimizer, learning rate, scheduler, rank,
alpha, LoKr factor, weight average (EMA), gradient clipping and the other optimizer and adapter settings of the run (the full list is
`COPYABLE` in `rulz_optimizer/yourruns.py`). A setting of that set the run did not record takes RulZ AI Trainer's
default and is marked **default** in the list, so none of the recommendation's own optimizer and adapter choices is
left mixed in with the run's. Before the recipe is used, RulZ AI Trainer checks the resulting config (as **Validate**
does); if it refuses it, the reason shows in the dialog and nothing changes. Without a trainer folder, or when the
trainer could not run the check, the recipe is used unchecked and the section says so. Steps, the save and probe
intervals, the batch size and the datasets stay as recommended.
The copied rows show a **Your run** chip instead of a confidence rating, with the run's name in its tooltip and why-text,
and the exported YAML says in its first lines which values came from which run. **Undo** brings back the recommendation
from before. This is advice you choose to follow: the recommendation never changes unless you click, and pressing
**Recommend settings** again starts clean. The Ask AI context names the run for those rows.

It needs a RulZ AI Trainer with run history. The blind votes need RulZ AI Trainer 4.17.0 or newer, and the likeness
scores on one common scale need 4.75.0 or newer; with an older trainer your runs are still listed and ranked by your
marks (and votes where there are any), without scores. With no trainer folder set, or a history that cannot be read, the section says so in one line.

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
not signed in or out of quota, the tab says so. The AI sees only the context file: no file paths outside your dataset
and run (warnings about unreadable files keep the file name only), no personal details. Preview it under *Context that will be sent*. The AI's answer is advice, not an order.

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

**Alpha and learning rate (0.3.6).** A plain LoRA's update is scaled by alpha / rank, so alpha only changes the
effective learning rate. RulZ AI Trainer keeps alpha = rank (scale 1). OneTrainer's presets use rank 16, alpha 1 and
3e-4, which acts like 3e-4 x 1/16 = 1.9e-5 at alpha = rank. A knowledge entry that quotes a rate from a source trained
at another alpha and rank can say so with `source_alpha` and `source_rank` next to its `learning_rate` value; the
loader converts it to alpha = rank (rate x alpha / rank) before it is used and the reason says so. Entries without them
are used as written. On the Runs tab, a LoRA run whose alpha differs from its rank shows its rate at alpha = rank, with
a warning when that is more than 3x above or below the recommendation for its model. Full fine-tunes, LoKr / OFT and the
Automagic, Keel and Hull optimizers (which set their own rate) are skipped. Alpha-only-scales-the-rate is a community
view (OneTrainer Discord, 2026-11), not something measured here.

**Scale LR to alpha = rank (0.3.8).** RulZ AI Trainer 3.48.0 has an opt-in `lr_alpha_scale` setting that trains at the
entered rate x rank / alpha, so the entered rate is the rate at alpha = rank. For a run with it on (and applying), the Runs
tab treats the entered rate as the alpha = rank equivalent and says it was scaled and what it trained at. The key is in the
trainer key list with default off. The Optimizer never turns it on in a recommendation.

## Limits

- Never tested with a real training run. Nothing here has been checked against a finished LoRA you were happy with.
- The recommendation is a starting point for **one person's character LoRA**, not a universal recipe.
- Run analysis reads the files the trainer writes; a run from a much older trainer may show less.
- The Queue buttons need a RulZ AI Trainer install on this PC; vast.ai also needs the fleet set up in the trainer.
- Settings are saved in `%APPDATA%\RulZ-AI-Trainer-Optimizer\settings.json` (Windows) or
  `~/.config/rulz-ai-trainer-optimizer/settings.json`.

## License

MIT, except the RulZ name and logo (see `LOGO-NOTICE.md`).
