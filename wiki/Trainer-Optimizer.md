# RulZ AI Trainer Optimizer

Helps you get a character LoRA right in [RulZ AI Trainer](RulzTrainer). It gives you starting settings with the reason
for each one, reads your finished runs to show what went wrong and what to change, and can ask an AI assistant on your
PC for a second opinion. It does not train anything and needs no graphics card.

![Recommend: a settings table with value, reason, confidence and sources](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/trainer-optimizer/screenshots/01-recommend.png)

> **The app has not yet been checked against a finished training run.** The recommendations come from a knowledge
> base of community reports, model cards, the trainer's documentation and our own measured runs, not from experiments
> this app ran. The export, queue and vast.ai steps are tested against the trainer's code, but have not been used on a
> real run. Treat the result as a starting point, and tell us what you find.

## What it does

- **Recommend:** pick a model, point the app at your dataset folder or folders, say what you want, and get a table of
  settings. Every row has the value, the reason, a confidence rating and the sources. Then save the config, check it
  with the trainer, or queue it on this PC or on vast.ai.
- **Runs:** read RulZ AI Trainer run folders. See face, body and combined likeness over the steps, the best checkpoint
  for each with its probe images, the problems the numbers show, and tick the flaws you see in the images. You get
  proposed fixes and a corrected config for the next run.
- **Ask AI:** send the knowledge for your model, your dataset summary, the recommendation and the run analysis to Claude
  Code, Codex, Grok Build or Antigravity (your choice) and read the answer.
- **Knowledge:** browse everything the recommendations are built from, one model at a time, read-only.

## What it does not do

- It does not train, and it never starts a run by itself. Queueing hands a config to RulZ AI Trainer, which does the
  training.
- It does not promise a good LoRA. The settings are a starting point for one person's character LoRA, not a universal
  recipe.
- It does not change your dataset, your trainer install or your run folders. Everything it writes to the trainer goes
  through the trainer's own code, so the file formats stay the trainer's.
- It does not send your dataset images to an AI. The scan counts and measures them and compares near-duplicates, and
  only that summary can be sent. (**Queue on vast.ai** does copy your dataset folders to your rented instance, because
  the run trains there.)
- One button does send images to an AI: **Ask AI to look at these samples** on the Runs tab sends up to 6 probe or sample images
  of a run. It shows them and asks you first, every time.

## How it fits with RulZ AI Trainer

The Optimizer sits next to the trainer. It reads the trainer's `output` folder, writes config files the trainer can
load, and uses the trainer's own Python to validate a config and add it to the trainer's queue.

| Step | Where |
| --- | --- |
| Choose settings | Optimizer, **Recommend** tab |
| Train | [RulZ AI Trainer](RulzTrainer) (this PC) or a vast.ai instance, see [Cloud and remote](RulzTrainer-Cloud-and-remote) |
| Look at the result | Optimizer, **Runs** tab, or the trainer's [Previous runs](RulzTrainer-Previous-runs) |
| Fix and go again | Optimizer, **Export the next config** |

You can use the Recommend tab and the Knowledge tab without the trainer installed: **Save YAML** writes a file you can
load in the trainer later. Validate and the two Queue buttons need a RulZ AI Trainer install on the same PC, and the
vast.ai queue also needs the trainer's vast.ai fleet set up.

## Start here

| If you want to… | Read |
| --- | --- |
| Install it and set the trainer folder, helper and export folder | [Getting Started](Trainer-Optimizer-Getting-Started) |
| Get starting settings, and save or queue them | [Recommendations](Trainer-Optimizer-Recommendations) |
| Find out why a finished run went wrong | [Run Analysis](Trainer-Optimizer-Run-Analysis) |
| Get a second opinion from an AI assistant | [Ask AI](Trainer-Optimizer-Ask-AI) |
| See what the advice is based on, or add a recipe | [Knowledge Base](Trainer-Optimizer-Knowledge-Base) |
| Fix a problem | [Troubleshooting](Trainer-Optimizer-Troubleshooting) |

## Requirements

- Windows 10 or 11 (it also runs under WSL / Ubuntu, see [Getting Started](Trainer-Optimizer-Getting-Started#wsl--ubuntu)).
- Python 3.11 or newer. The launcher installs it for you if it's missing.
- No graphics card.
- Optional: a RulZ AI Trainer install on the same PC (for Validate and Queue), and one or more of the Claude Code, Codex,
  Grok Build or Antigravity command line tools, signed in (for Ask AI).

It runs on your own computer and listens only to your own computer by default.

## Links

- Source code: <https://github.com/speedyrulz/RulZ-AI-Tools-Suite/tree/main/apps/RulZ-AI-Trainer-Optimizer>
- Full technical README: [README](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/RulZ-AI-Trainer-Optimizer/README.md#readme)
- Report a bug or request a feature: [Issues](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/issues)
- License: MIT. The RulZ name and logo are excluded from it (see [LOGO-NOTICE](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/RulZ-AI-Trainer-Optimizer/LOGO-NOTICE.md)).

## What's new

| Version | Highlights |
| --- | --- |
| **0.48.5** | The new look: the headings in the bar on the left are in normal letters instead of capitals. |
| **0.48.4** | After you answer a question with the keyboard, the focus is back on the button that asked it instead of at the top of the page. |
| **0.48.3** | **Easier to read and to use without a mouse, from an audit of the screens.** Findings and fixes have plain names ("Copies training photos", `learning_rate × 0.5`) instead of ids, scores have one decimal, and the help that was cut off inside long field labels is printed under the field. **Knowledge** opens on the model you picked on **Recommend** and prints what the ratings mean. A tab opens at its top. **Find runs** keeps the keyboard inside the panel and closes with Esc from every field. A screen reader hears names for dialogs, checkboxes, headings and the likeness chart. In the new look a long model summary is cut with **More**, and **Save settings** stands above **Appearance**, which it does not save. |
| **0.48.2** | **Speed fix from an audit.** The **Recommend** tab reads the saved dataset checks of several folders at the same time and shows each one when it is there. |

<details>
<summary>Versions 0.38.0 to 0.48.1</summary>

| Version | Highlights |
| --- | --- |
| **0.48.1** | **Fixes from an audit of the screens.** Without a scanned dataset the recommendation says that it uses defaults for the dataset size. The first question about dark or light works with the keyboard. |
| **0.48.0** | **Recommends Fizgig's preview recipe** when your RulZ AI Trainer is 5.32.0 or newer: samples and likeness probes render with the models, LoRAs, steps and CFG of Fizgig's previews. An older Trainer gets the recommendations it had. A run's own next settings keep that run's recipe. See [Recommendations](Trainer-Optimizer-Recommendations) |
| **0.47.1** | **Fixes from an audit.** A run that was resumed, or restarted after a GPU memory error, is read with its earlier logs. RulZ AI Trainer's own best LoRA is offered under best checkpoints. **Propose fixes** no longer offers changes the Trainer would refuse with the run's other settings. Race runs and the time estimate open faster, and the app starts faster on Windows. |
| **0.47.0** | **Knows RulZ AI Trainer 5.21.0's signal correction noise** (`signal_correction_noise`): race rows and knowledge files can use it. The Optimizer does not recommend it, because it has not been measured yet. |
| **0.46.0** | **Hints from your other people.** On the **Recommend** tab, **Your runs** now shows settings that your **Good** runs of at least 2 other people share, with the counts, and can copy one run's recipe, with **Undo**. Two people with the same placeholder trigger, such as `ohwx`, are no longer mixed. See [Recommendations](Trainer-Optimizer-Recommendations#hints-from-your-runs-of-other-people) |
| **0.45.0** | **Ready to train?, and saved people.** The **Recommend** tab sums up all its checks after a scan, says what to fix first and names every check that was not run. The people you train are saved, so picking one fills the page for them. See [Recommendations](Trainer-Optimizer-Recommendations#saved-people) |
| **0.44.0** | **See which photos were copied.** Under `memorized`, the **Runs** tab now names the training photos the run copied, at which steps, and whether they are near-duplicates, with the pictures when their folder is known. Only folders you scanned, saved or gave are looked in. See [Run analysis](Trainer-Optimizer-Run-Analysis#what-the-numbers-show) |
| **0.43.0** | **The step to use, not just the best score.** The **Runs** tab shows the **best usable step**: the highest score that copies no photo, loses no body and passes the prompt check, with a button to copy it to ComfyUI. Runs with held-out photos show where learning on them peaked, and `memorized` names the region. When a run went wrong after that step, a shorter run is offered, unticked |
| **0.42.0** | **One answer from a two-seed race.** **Race these** can queue both seeds at once, with the cost of both, and **Queue seed 2 only** if just the first got in. The **Runs** tab joins the two into one verdict that counts only when both agree. The **Recommend** tab shows it beside the raced setting, with **Use this side** and **Undo** |
| **0.41.0** | **Your ticks are remembered.** The flaws you tick on the **Runs** tab are saved per run and come back when you open it again. With **I have looked at this run** you say that you are done. **Did the fix work?** now lists each flaw as gone, still there, new, not reviewed or cannot be judged, and shows your mark of both runs |
| **0.40.2** | **Bug fixes, and names stay out of Ask AI.** **Queue locally**: a job name that is already used no longer stops the trainer's queue; the run gets the next free name. **Runs**: photos that already look alike no longer cause a false `memorized`, and **Did the fix work?** no longer compares with the wrong run when a job name was used twice. **Recommend**: an empty GPU memory field is pointed out, with a **Detect** button beside it, and the model variant is remembered. **Ask AI** sends no dataset folder paths, trigger words or folder names any more |
| **0.40.1** | **Fixes from an audit.** **Start**: an app folder whose Python environment lost `pip` repairs itself, a port that is not a number gives a clear message, and Pillow 13 closes known security holes in older versions. On Linux `./start-linux.sh` works as documented instead of being refused. **Queue**: a damaged trainer queue file is kept aside instead of being written over, and a queue that cannot be written says why. **Ask AI**: folder names in the recommendation, the scan warnings and the proposed fixes are no longer sent. **Runs**: a damaged file in a run no longer stops the page or, when it is nested without end, closes the app, a run that fails to open has a **Try again** button, and the **Run** list follows the run you opened from the recent runs. On Windows, **Quit** no longer closes a RulZ AI Trainer you opened from the app. |
| **0.40.0** | **FLUX.2 Klein 9B samples and probes on the distilled model**, at 4 steps and CFG 1, as RulZ AI Trainer 5.2.0 does. It is much faster, but the distilled model is a gated download of about 9 GB: accept its license on Hugging Face first. Users report that likeness looks better on Base, so check your final checkpoints there. The fixes for no likeness and plastic skin switch a run to Base, now at 40 steps and CFG 4.5. Probe scores from the two are not comparable. |
| **0.39.1** | **Less memory.** Results are the same. **Runs**: making the small copies of probe and sample images takes about a third of the memory it did for ordinary images, a run with a very long log takes about half, and preparing images for an AI takes less too. **Recommend**: scanning very large images no longer decodes them all at once, and reading a trainer history of hundreds of runs takes up to two thirds less. A page you close or refresh no longer stays in memory, with the run it had open, until the app is closed. On Linux the app gives memory back after it has read pictures, instead of keeping it until it is closed. |
| **0.39.0** | **Try the new UI (preview).** A button at the top right switches to the new RulZ look: a rail on the left with your recent runs, what is running and the state of RulZ AI Trainer; **Recommend** with your choices at the left and the result at the right; **Runs** in three views (Overview, Samples, Fix it); a page size setting. The page is not reloaded, so nothing you were doing is lost. The old look stays the default. See [The new look](Trainer-Optimizer-Getting-Started#the-new-look-preview). |
| **0.38.5** | **Faster again.** The first page opens sooner after a start. **Recommend**: scanning a folder of JPEG photos is several times faster, and scanning again after you edited captions takes a moment, because images that did not change are not read again. With RulZ AI Trainer 4.170.4 the saved dataset check shows about two seconds sooner. **Runs**: finding runs, opening a long one and its live check take less time. |
| **0.38.4** | **FLUX.2 Klein 9B recommendations sample without a turbo LoRA**, at 20 steps and CFG 3.5, as RulZ AI Trainer 4.170.3 does: the turbo LoRA recommended before broke every preview. The app also knows the settings the Trainer added up to that version. |
| **0.38.3** | **Quit really ends everything.** Quit in the tray icon menu now also ends a program that the app started while it was shutting down. Before, such a program could stay running after the app was gone. |
| **0.38.2** | **Faster and lighter.** The app starts about a second sooner, because the check at every start no longer loads its largest library only to throw it away. **Runs**: a run opens faster, runs you looked at earlier no longer stay in memory until the page is reloaded, and finding the run a config came from is quick even when its folder was moved. **Recommend**: the first time estimate after a start comes several times sooner. Results and settings are unchanged. |
| **0.38.1** | A program on the app's port that is not a web server no longer stops the tray icon with an error: the start now says that the port is in use. |
| **0.38.0** | **Fixes from an audit: 65 bugs.** **Recommend**: MiniMax-H3 with video clips no longer gives a config the trainer refuses; a base config keeps `compile_model`, both Wan files and the linked model, and is checked against the chosen variant; clips count toward the steps only in recipes that train them; captions saved as UTF-16, with a byte order mark or in the Windows encoding are read, as are JSON captions, video captions, `.avif`, `.avi` and `.m4v`; phone photos are measured the way they are shown; a trigger of several words no longer gives a false warning; the time estimate compares the resolution really trained; the job name follows the model, so a new recommendation no longer saves over the earlier config. **Runs**: the checkpoints of Wan 2.2 14B's two experts and images of runs with several people are found; a resumed run shows only the kept part; a race is compared over equal steps only, without rows that were dropped, and each racer is read on its own; a crashed run says so. **Queue on vast.ai** asks before it uploads files outside the dataset folders and refuses missing datasets. **Start**: Python 3.11 or newer is needed, outdated packages are updated, an HTTP proxy no longer confuses the start, and a damaged or read-only settings file no longer stops the page. |

</details>

<details>
<summary>Older versions</summary>

| Version | Highlights |
| --- | --- |
| **0.37.0** | The advice catches up with RulZ AI Trainer 4.159.0, which removed Automagic 4 and the first Keel. Nothing the Optimizer suggests names a removed optimizer any more: the Krea 2 and Qwen-Image 2.1 "try Keel" fixes now suggest Keel5, marked as a guess (unmeasured: Keel5 has never run on a real model; race it against adamw8bit and automagic3), with the default 2e-5 floor instead of the old runs' 1e-8. The advice about Automagic 4 (MiniMax-H3-Image, P-H3-Image, MOSS, FIBO 2, the general notes) says it was removed and that Automagic 5 is unmeasured; the measured results stay as they were, credited to the first Keel and to Automagic 4. The Wan 2.2 A14B notes say how Automagic 5 and Keel5 keep each expert's rates apart. |
| **0.36.1** | Follows RulZ AI Trainer 4.159.0, which replaced Automagic 4 and Keel with Automagic 5 and Keel5: the run analysis and the race check know the new names, and an older run or config that names `automagic4`, `keel` or `keel_fb` is read as the Trainer now trains it (`automagic5`, `keel5`, `keel5_fb`). The MiniMax-H3-Image race against the Fizgig preset now runs Automagic 5, as the Trainer's Fizgig button does; the Trainer refuses Automagic 4 in a race. |
| **0.36.0** | Testing without interrupting you: when a coding agent such as Claude starts the app to test it, it sets `RULZ_BACKGROUND=1`, and the app then opens no browser tab by itself. Started the usual way, nothing changes. |
| **0.34.1** | **Stop and Quit always close the tray icon.** If the icon's right-click menu was open while the app was stopping, the app ended but its tray icon stayed, the launcher kept saying it was still running, and every later Stop was ignored. The tray now closes its menu and then itself. |
| **0.34.0** | **Ostris MGIT.** The knowledge base has a recipe for the Trainer's new experimental model (Trainer 4.122.0), with the memory and speed measured in our own runs. The app also knows the Trainer's newer settings, such as module dropout and the Keel timestep switches. |
| **0.33.2** | **Faster pages.** After the first load, a page opens in well under a tenth of a second instead of about a third. The Knowledge tab is built when you first open it, and the app remembers for 30 seconds which AI tools are installed. The image grids on the Runs tab load small copies; click an image for the full-size original. |
| **0.33.1** | Only the app's own tests changed: they no longer read the vast.ai instances saved on the PC that runs them. Nothing changes in the app. |
| **0.33.0** | **MiniMax-H3: video clips in a character set.** A set with clips now starts at **73 frames** (about 3 seconds) at 512 px instead of 39 frames; with 24 GB of VRAM or less, 39 frames at 384 px instead of 22. New notes say what users report on clip size and length, which frame counts H3 takes, how RulZ AI Trainer cuts a long clip and stretches a short one, and what to lower first when memory runs out. From community reports; 73 frames is not yet tested in RulZ AI Trainer. |
| **0.32.0** | The launcher (1.39.0 or newer) can stop this app: **Stop** on its page in the launcher asks the tray icon to quit. If a job is running, or the app does not say whether one is, the tray asks first on its own Yes/No box (**No** keeps it running). **Quit** on the tray icon now also asks when it cannot tell whether a job is running. |
| **0.31.1** | **Fixes from a live test** on a rented RTX 5090. **Runs** finds vast.ai runs you downloaded: `<download folder>/<instance>/<job>`, also in the download folder chosen on RulZ AI Trainer's **Fleet** page (before, none showed), and the time estimate counts them as vast.ai runs. The **Race verdict** counts the last row's final probes. A trainer folder without its own Python now says so plainly. The **Ask AI to look at these images** confirm names the company the images go to. |
| **0.31.0** | **Experiments.** **Recommend**: a setting rated **Disputed** with a known other value gets **Race these**, a RulZ AI Trainer race config of your settings, each other side and a **twin** noise-ruler row (nothing dropped early, cost shown as rows x steps, optional second-seed copy); the trainer's own **dataset check** (headshots / waist-up / full body, its warnings, the matching dataset rules), readable here and runnable on the CPU. **Runs**: a **Race verdict** card for race runs; **Ask AI to look at these images** sends up to 6 images to your AI helper after a confirm every time and suggests flaws to tick. See [Recommendations](Trainer-Optimizer-Recommendations#race-a-disputed-setting) and [Run analysis](Trainer-Optimizer-Run-Analysis#ask-ai-to-look-at-your-images). |
| **0.30.0** | **Your own runs in the recommendation.** **Runs**: mark a run **Good**, **OK** or **Bad** (kept on this PC). **Recommend**: a **Your runs** section compares your earlier runs of the same model and subject from RulZ AI Trainer's run history, by your mark, then blind votes, then likeness on one common scale, names the best one and why, and adds a line per setting on what it used. **Use this run's recipe** copies that run's optimizer and adapter settings together, after the trainer checks them, with **Undo**. The time estimate now counts runs started with the model family on Auto. See [Recommendations](Trainer-Optimizer-Recommendations#your-runs). |
| **0.29.1** | **Quit stops the app properly.** Tray **Quit** now asks the app to shut down on its own first and waits for it (up to 10 seconds) before it falls back to ending it by force, so the app can close its connections and clean up. Then it ends anything the app started that is still running. |
| **0.29.0** | **Did the fix work? and a live check.** **Runs**: a next config exported from the Runs tab is remembered with the run it came from and the fixes you ticked; opening the run trained from it shows **Did the fix work?**: Better, Worse or Too close to call (inside the probe noise), with before and after scores, the best step, the fixes and the settings that differ. A run that is not finished gets a **Live check** that re-reads it every minute and warns about likeness peaked and falling, a non-finite loss, out of memory or a collapsed Automagic rate (warnings only). **Recommend**: with probes on, `likeness_patience` 5, the trainer's own early stop. See [Run Analysis](Trainer-Optimizer-Run-Analysis). |
| **0.28.0** | **Copy to ComfyUI, time and cost estimate, caption checks, thin knowledge.** **Runs**: a **Copy to ComfyUI** button next to each best checkpoint puts it in ComfyUI's loras folder as `<job>_step<step>_<kind>.safetensors` and never replaces a different file without asking (needs RulZ AI Trainer 4.14.0). **Recommend**: how long the run will train under **Queue locally**, and time plus cost under **Queue on vast.ai**, from your own earlier runs of the same model (needs runs from trainer 4.10.0 or newer; never made up). **Recommend**: caption checks after a scan (trigger word missing, very short or long captions, fixed traits such as hair colour). **Knowledge**: a **Where the knowledge is thin** section per model and for all models. See [Recommendations](Trainer-Optimizer-Recommendations), [Run Analysis](Trainer-Optimizer-Run-Analysis) and [Knowledge Base](Trainer-Optimizer-Knowledge-Base). |
| **0.27.0** | **Tray icon instead of a console window.** The app now runs with an icon in the system tray (notification area) instead of a console window on the taskbar. Right-click the icon for **Open in browser**, **Open log** and **Quit**; Quit asks first while an AI helper question or a queued run is still being sent, then stops the app and everything it started. Starting it a second time opens the browser instead of a second copy. Output goes to a log file in the app's `logs` folder. The launcher's **Show console window** switch (or `--console`) brings the console back. An install made before this version keeps the console until its next update. In tray mode a port taken by another program gives an error naming the port; with `--console` the app still moves to the next free port. |
| **0.26.3** | Listening on IPv6 works: with `--host ::1` (or `[::1]`) the app starts on the port you asked for, opens at `http://[::1]:<port>`, and a second start finds the running one. When listening on a specific network address, the app now also checks for a running copy at that address. |
| **0.26.2** | The host-name check from 0.26.1 now also turns on when the listen address is another spelling of this PC (`[::1]`, `localhost.` or any `127.x.x.x`), and the app then also answers at that address. |
| **0.26.1** | Security: while the app listens on this PC only (the default), it answers only requests addressed to `localhost`, `127.0.0.1` or `[::1]`, so a web page cannot reach it through a look-alike host name. Probe image links now use random codes instead of ones worked out from the folder path. |
| **0.26.0** | Fixes and speed-ups from an audit. Run analysis now reads the trainer's normalised likeness scores correctly, so the "no likeness", "peaked early", "slow" and "unstable" diagnoses work on real runs. A race run's chart, best checkpoints and probe images stay with one racer. **Save YAML** asks before replacing a file it did not write. Timeouts of the AI helper and the trainer stop the whole command. A damaged settings file is never written over. Scanning a dataset is about three times faster. The chart uses the trainer's neutral tones. |
| **0.25.0** | Community training facts from a review of trainer communities' logs, added to the general notes and 14 recipes (Z-Image, LTX-2.3 and 2.5, Wan 2.2, SDXL, Anima, FLUX.2 and FLUX.3 Klein, MiniMax-H3, MOSS, Krea 2, Qwen-Image 2.1), each graded by how well it is backed and marked as not measured here. Z-Image Base previews now use 30 steps. Corrected: a LoKr of 1-1.6 GB at factor 4 and full rank is normal, not a sign of a missing factor. Settings that would need a test race (Z-Image Base optimizer, step caps) are listed as facts only. |
| **0.24.0** | Krea 2's recipe follows our December races on a rented GPU (two or three seeds per option): the base recipe now uses automagic3 (start 1e-4, weight decay 1e-5) and trains blocks 4-23 only (files 84 MB instead of 114 MB), the likeness goal uses LoKr factor 4 (OFT block 32 on cards of 16 GB or less), and the quick goal trains at 0.25 MP only. Each change was raced alone; together they are untested. |
| **0.23.0** | Knows the trainer's settings up to 4.69.0, including `combined_lokr_lr_ratio` (the LoKr part's learning rate ratio in the OFT + LoKr, LoRA + LoKr and OFT + LoRA + LoKr adapters). |
| **0.22.0** | Knows the trainer's settings up to 4.68.0, including `merge_loras` (the LoRAs merged into the model before training), which a config built from a run's own config keeps with the model settings. |
| **0.21.0** | Knows the trainer's settings up to 4.65.0, including `oftlora_oft_lr_ratio` (the OFT + LoRA adapter's rotation learning rate ratio). |
| **0.20.0** | Knows the trainer's settings up to 4.64.0, including `background_kept`. |
| **0.19.0** | Knows the trainer's settings up to 4.63.0, including the `prodigyplus` optimizer and its `prodigyplus_args`. |
| **0.18.1** | Text fix: the first-start *Choose your look* window no longer says the look can also be changed in Settings. The sun / moon button at the top right is the only place. |
| **0.18.0** | Knows the trainer's settings up to 4.61.0, including `ema_on_cpu` (where the weight average is kept). Like `block_swap`, it is kept from your own config when a recommendation is exported, since it depends on your machine. |
| **0.17.0** | Knows the trainer's settings up to 4.53.0: `finetune_step_in_backward` (4.47.0), `fused_lora` (4.50.0) and `delora_lambda` (the DeLoRA adapter, 4.53.0). No recipe recommends them yet. It includes 0.16.0, which had no release of its own. |
| **0.15.0** | Knows **Anima** (RulZ AI Trainer 4.45.0): its starting settings (rank 16, Muon 1e-4 for characters, 5e-5 for styles, all marked as guesses from Fizgig's and the community's values) and the trainer's settings up to 4.45.0. |
| **0.14.0** | Knows the trainer's settings up to 4.44.0, including `reg_caption` (one caption for regularisation pictures without one) and `sample_speed_boost`. |
| **0.13.0** | Accepts the **`came`** optimizer in settings (RulZ AI Trainer 4.38.0), and knows the trainer's settings up to 4.36.0 (Element boost, sample end and reference pictures, per-person likeness and others). No recipe recommends `came` yet. |
| **0.11.1** | The Wan 2.2 A14B recipes no longer say Keel blends the two experts (RulZ AI Trainer 4.29.0 keeps a sensitivity reference per expert); adamw8bit stays the recommendation. |
| **0.11.0** | Knows **Wan 2.2 T2V-A14B** and **I2V-A14B** (RulZ AI Trainer 4.27.0): recipes with starting settings from Wan-AI, ai-toolkit and lightx2v (graded documented or guessed, nothing measured yet), with adamw8bit, both experts and `expert_switch_every` 10; LoRA Isolation is off, as the trainer refuses it for A14B. |
| **0.10.0** | Knows **LTX-2.3** and **LTX-2.5** (RulZ AI Trainer 4.26.0): recipes with starting settings from Lightricks' documentation and trainer (graded documented or guessed, nothing measured yet), including `audio_loss_weight`. |
| **0.9.0** | Knows **Wan 2.2 TI2V-5B** (RulZ AI Trainer 4.25.0): a recipe with starting settings from the model's documentation and from ai-toolkit (graded documented or guessed, nothing measured yet). Pictures train as one-frame videos in the recipe, so LoRA Isolation stays available. |
| **0.8.0** | Knows RulZ AI Trainer 4.24.0's learning-rate settings `automagic_lr_reset`, `automagic_lr_reset_to`, `keel_lookahead_lr_to` and `keel_lookahead_lock`, so configs that use them are read and checked correctly. |
| **0.6.3** | Knows RulZ AI Trainer 4.22.0's dataset setting `control_dir` (FIBO 2.0 edit training), so configs that use it are read and checked correctly. |
| **0.6.2** | Knows the settings of RulZ AI Trainer up to 4.21.0 (among them `resume_force`), so configs from newer trainers are read and checked correctly. |
| **0.6.1** | Knows the settings of RulZ AI Trainer up to 4.16.0 (among them the experiment tags, weight noise and the reward probe cadence), so configs from newer trainers are read and checked correctly. |
| **0.6.0** | Knows RulZ AI Trainer 4.8.0's `checkpoint_save_attention` setting (Keep attention outputs), so configs that use it are read and compared correctly. |
| **0.5.0** | Ideogram 4 recipe updated from the community channels (June 2026 training talk): LoKr factor 4, Automagic 3 at 1e-5, logit-normal timesteps with resolution shift, 512/768/1024 buckets, about 200 steps per image (3000 to 8000), a checkpoint every 250 steps, previews without the turbo LoRA, matching RulZ AI Trainer 3.56.0's wizard. Caption format is now marked disputed, bbox numbers are 0-1000 whatever the resolution, and the identity-bleed fix switches to AdamW 8-bit at 5e-5 with isolation. The learning rate is kept for Ideogram's Automagic recipe. |
| **0.4.0** | MOSS-Image recipe updated from the community channels up to 19 November 2026. It now sets weight decay 1e-4 (reported runs used 5e-5 to 2e-4; the trainer's default is 0.01) and EMA 0.98. Claims the newer reports contradict are softened: Base vs SFT, 512-only buckets, and judging with the DMD2 turbo LoRA at low strength. It adds the high-noise vs balanced timestep dispute, LoKr preferred over LoRA, and character LoKrs trained on the late blocks only. |
| **0.3.9** | Knows RulZ AI Trainer 3.50.0's `sweep_split` (split region sweeps with the training GPU). It is in the trainer key list with default off; the Optimizer never turns it on itself. |
| **0.3.8** | Knows RulZ AI Trainer 3.48.0's `lr_alpha_scale` (Scale LR to alpha = rank). When a run had it on, run analysis counts the entered learning rate as the rate at alpha = rank and says the run was scaled. The Optimizer never turns it on itself. |
| **0.3.7** | Knows RulZ AI Trainer 3.43.0's second-GPU switches (`sample_async`, `maps_async`, `sweep_async`); it does not turn them on. |
| **0.3.6** | Alpha-aware learning rates. Knowledge entries can say at which alpha and rank a quoted rate was trained, and the Optimizer converts it to RulZ AI Trainer's alpha = rank (OneTrainer's 3e-4 at rank 16, alpha 1 becomes 1.9e-5). Run analysis shows the rate a run with alpha unlike its rank acts like, and warns when it is more than 3x off the recommendation. Adds the OneTrainer alpha view and the Klein presets' 10x learning rate as community sources; the Optimizer's own Klein rates were checked and are not affected. |
| **0.3.5** | Knows RulZ AI Trainer 3.40.0's `resolution_shift` and turns it on for Krea 2, Qwen-Image 2.1, FLUX.3 Klein, MOSS-Image, Ideogram 4 and FIBO 2, unless the suggested timestep sampling is *reference* (which already carries the shift). |
| **0.3.4** | Knows RulZ AI Trainer 3.38.0's new block audit settings (`block_audit_every`, `block_audit_groups`, `block_audit_seeds`). |
| **0.3.3** | Knows RulZ AI Trainer 3.37.0's new `remote_render` setting. |
| **0.3.2** | Knows RulZ AI Trainer 3.36.0's new settings (the `rex` and `cosine_restarts` schedules, *Final lr share*, *Warm-up share*, *Restart cycles*, the Adam betas and epsilon, and each dataset's *Loss weight* and *Per epoch* cap). |
| **0.3.1** | Knows RulZ AI Trainer 3.35.0's new settings (*Repeats from folder names*, *One caption per line*). |
| **0.3.0** | Starting settings for **Z-Image** Base and Turbo (new in RulZ AI Trainer 3.34.0): Turbo with the training adapter, Base without; every setting is marked as a guess. |
| **0.2.0** | Starting settings for **FLUX.2 Klein 4B** (new in RulZ AI Trainer 3.33.0). Nothing is measured on 4B yet, so every setting is marked as a guess; samples use 50 steps at CFG 4.0 like the trainer. The FLUX.2 Klein 9B file no longer rules 4B out and points to the new file. |
| **0.1.0** | First version. Recommend with reasons, confidence and sources for twelve models; export, validate, local and vast.ai queue; run analysis with proposed fixes and a corrected next config; Ask AI with Claude Code, Codex, Grok Build or Antigravity; a read-only Knowledge tab. Never checked against a finished training run. |

</details>
