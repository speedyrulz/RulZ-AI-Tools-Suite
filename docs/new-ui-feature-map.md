# New UI feature map (classic to new)

The Trainer's web UI is being rewritten as a React front end (served at `/app/`) beside the classic NiceGUI UI (served
at `/`). This map lists every feature of the classic UI, where it goes in the new one, and the phase that brings it.
Every row must be done before the new UI becomes the default (phase 8).

**Keep it current:** every Trainer change that adds or moves a feature of the classic UI adds or edits its row here,
in the same pull request. A new setting needs no row: it goes into the settings list (`settings_schema`, from phase 1
release 2) and shows in the new UI's Train place without extra work.

W = `webui.py`, V = `rulztrainer/vastui.py` (line numbers as of 4.71.3). Status: blank = not started, `done` = in the
new UI.

| Old place | Feature | New place | Phase | Status |
| --- | --- | --- | --- | --- |
| Header W:20745 | Disk chip, credit chip V:1669, theme | Top bar machine chip, theme | 1 | done |
| Run strip W:20782 | State, progress, ETA, live line | Run pill; the full line on the run page | 1 | done (run page line: phase 2) |
| Footer W:25626 | Run on, Add to queue, Start/Send, Stop, Kill | Train summary (Start, Queue, Send); run page (Stop, Kill) | 2-3 | Stop, Kill done; Start, Add to queue done (4.84.0); Send: phase 6 |
| Monitor W:24506 | Stat tiles, machine tiles | Run page Overview; GPUs > This PC | 2 | run page done (GPUs place: phase 6) |
| Monitor | Loss, gradient norm, identity, likeness probes and controller chips | Run page Overview and Charts | 2 | done |
| Monitor | Probe and sample galleries (`StepGallery` W:7731) | Run page Pictures | 2 | done |
| Monitor | Region watch (hand copy W:24827, `RegionBlock` W:18635) | One region component, run page Charts | 2 | done |
| Monitor | Per-image loss watch table | Run page Charts | 2 | done |
| Monitor | Configuration race table, Continue from, Drop | Run page Overview (race strip) | 2 | done |
| Monitor | Queue, Notifications, when the queue is empty | Runs > Queued; first Settings page | 2 | done |
| Monitor | Saved files (`JobFiles` W:5569), Copy to ComfyUI and its folder, Log | Run page Files, Log; Settings > ComfyUI | 2 | done |
| Samples tab W:9243 | Newest 120 samples, videos, columns | Run page Pictures (any run, no folder box) | 2 | done |
| Training maps tab W:9377 | Map viewer, play | Run page Training maps | 2 | done |
| Previous Runs W:16754 | Run table, rename, remove, change save folder | Runs list; Settings (save folder) | 2 | done |
| Previous Runs | Open in Train tab, Queue again, Continue | Run page: Run again, Continue | 3 (moved from 2: they need the Train page's logic) | Run again done (4.84.0); Continue for a run trained on this PC: a later release |
| Previous Runs | Keep newest N, Make report, Export spreadsheet | Run page Files and actions | 2 | done |
| Classic header | "Try the new UI" button; "Back to the classic UI" link in the new UI | Classic header (opens Runs until phase 3); new UI settings menu | 2 (link: 1) | done |
| Wizard W:11992 (7 pages) | Goal, model cards, photos, training, samples and probes, extras, review | Train, Guided | 3 | release 3 |
| Train tab W:20884 (17 sections) | Every setting | Train, All settings (schema-driven) | 3 | done (4.84.0) |
| Train > Job | Config load/save/upload/download/reset, identity preset | Train: recipes, the config menu | 3 | config menu and identity preset done (4.84.0); recipes: release 3 |
| DatasetPicker W:2553 | Per-dataset repeats, weight, trigger, kind, resolutions | Train > Dataset | 3 | done (4.84.0) |
| Train > Configuration race | Race setup | Train > Experiment | 3 | done (4.84.0) |
| Train > Probe noise check | Probe noise check | Train > Likeness button | 3 | release 3 |
| Train > Seed soup, Post-hoc EMA | Average finished LoRAs or checkpoints | Compare | 4 | |
| Previous Runs | Identity, likeness, region sweeps, maps, probe images (ticked runs) | Compare | 4 | |
| Previous Runs | Experiments, Your votes, Blind compare W:14014 | Compare | 4 | |
| Previous Runs | Compare settings, Score sample folders | Compare | 4 | |
| Previous Runs | Model card (`modelcard_ui.py`) | Pick this file > Model card | 4 | |
| Test LoRAs W:16083 | LoRA tests, results grid, Pick (relabel only today) | Compare > Test LoRAs; Pick this file | 4 | |
| Test LoRAs W:15915 | Intruder reduction | Run page Files | 4 | |
| Dataset tab W:8248 | Datasets, create, add folder, HF zip, upload, captions, refs | Datasets | 5 | |
| Dataset tab | Look consistency filter, Check dataset | Datasets | 5 | |
| Fleet W:19173 | Instance cards, menus, Render on this PC | GPUs > instances | 6 | |
| Fleet | Fleet queue and Add a run, split race | Runs > Queued (per instance); Train > Where to run | 6 | |
| Fleet | Automatic downloads, watches and events | GPUs > Automation | 6 | |
| Fleet | Past runs, compare (copy of Previous Runs) | Runs list and Compare (one copy) | 6 | |
| Fleet | Open WebUI (second browser tab) | Run page through the relay | 6 | |
| Rent GPUs V:1790 | Account, credit, spend, instances, machines lists, market, rent dialog | GPUs > Rent, Spend | 6 | |
| Send dialog V:2717 | Where, what goes up, after the run, cost | Train > Where to run and the summary | 6 | |
| Help W:25923 | Manual (45 sections) | Help panel topics, Ctrl+K | 7 | |
| First visit W:25798 | Choose your look | First-run guide | 7 | |

## Routes and stored keys that must keep working

Kept or redirected when the classic UI goes: `/rz-image`, `/rz-video`, `/rz-blind/{token}` (pictures stay name-free),
`/rz-lora`, `/rz-likeness-xlsx`, `/rz-compare-xlsx`, `/rz-history-xlsx`, `/rz-job-zip`, `/rz-upload/{token}`,
`/rz-test-image`, `/rz-test-file`, `/assets`. Browser storage keys `rulz.theme` (the new UI reads it already),
`rulz.xaxis`, `rulz.runon`.
