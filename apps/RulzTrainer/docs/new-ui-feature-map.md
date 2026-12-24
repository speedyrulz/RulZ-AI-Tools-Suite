# New UI feature map (classic to new)

The Trainer's web UI was rewritten as a React front end (served at `/app/`) beside the classic NiceGUI UI (served at
`/classic`). Since 5.0.0 `/` opens the new UI. This map lists every feature of the classic UI, where it goes in the new one, and the phase that brings it.
Every row had to be done before the new UI became the default (phase 8, 5.0.0), and so did every row under
"Overhaul (before 5.0.0)" below.

**Keep it current:** every Trainer change that adds or moves a feature of the classic UI adds or edits its row here,
in the same pull request. A new setting needs no row: it goes into the settings list (`settings_schema`, from phase 1
release 2) and shows in the new UI's Train place without extra work.

W = `webui.py`, V = `rulztrainer/vastui.py` (line numbers as of 4.71.3). Status: blank = not started, `done` = in the
new UI.

| Old place | Feature | New place | Phase | Status |
| --- | --- | --- | --- | --- |
| Header W:20745 | Disk chip, credit chip V:1669, theme | The rail's Disk and Credit lines (the top bar's machine chip before 4.130.0), theme | 1 | done |
| Run strip W:20782 | State, progress, ETA, live line | The rail's running card (the run pill before 4.130.0, and still on a phone); the full line on the run page | 1 | done (run page line: phase 2) |
| Footer W:25626 | Run on, Add to queue, Start/Send, Stop, Kill | Train summary (Start, Queue, Send); run page (Stop, Kill) | 2-3 | done (Start, Add to queue 4.84.0; Send 4.104.0) |
| Monitor W:24506 | Stat tiles, machine tiles | Run page Overview; GPUs > This PC | 2 | done (GPUs place 4.104.0) |
| Monitor | Loss, gradient norm, identity, likeness probes and controller chips | Run page Overview and Charts | 2 | done |
| Monitor | Probe and sample galleries (`StepGallery` W:7731) | Run page Pictures | 2 | done |
| Monitor | Region watch (hand copy W:24827, `RegionBlock` W:18635) | One region component, run page Charts | 2 | done |
| Monitor | Per-image loss watch table | Run page Charts | 2 | done |
| Monitor, Previous Runs | Clarity: chart, Softer marks, per-person and race columns, picture captions, Measure clarity | Run page Charts, Overview card, Pictures; Compare (Clarity charts, Measure clarity per run) | new in both | done (4.106.0) |
| Monitor | Configuration race table, Continue from, Drop | Run page Overview (race strip) | 2 | done |
| Monitor | Queue, Notifications, when the queue is empty, keep this PC awake, the GPU-in-use warning, the automatic test when a run ends | Runs > Queued; first Settings page | 2 | done |
| Monitor | Saved files (`JobFiles` W:5569), Copy to ComfyUI and its folder, Log | Run page Files, Log; Settings > ComfyUI | 2 | done |
| Page top (Send to) | "Folder sent from <app>" with Use as dataset and Dismiss (`build_sent_folders`) | Shell: every page, `SentFolders` | Send to | done (both UIs) |
| Monitor, Previous Runs | Send to RulZ Render beside Copy to ComfyUI (`JobFiles.send_to_studio`) | Run page Files: Send to RulZ Render | Send to | done (both UIs) |
| Samples tab W:9243 | Newest 120 samples, videos, columns | Run page Pictures (any run, no folder box) | 2 | done |
| Training maps tab W:9377 | Map viewer, play | Run page Training maps | 2 | done |
| Previous Runs W:16754 | Run table, rename, remove, change save folder | Runs list; Settings (save folder) | 2 | done |
| Previous Runs | Open in Train tab, Queue again (This PC), Continue | Run page: Run again, Continue; Runs > Queue again | 3 | done (Run again 4.84.0; Continue for a run trained on this PC 4.96.0) |
| Previous Runs | Queue again on the Fleet, with the upload check | Runs > Queue again > Queue on: Fleet (plan, then confirm) | parity | done (4.105.0) |
| Previous Runs | Import old runs (and the start-up import) | Runs list > Import old runs; the server starts the import once | parity | done (4.105.0) |
| Previous Runs | Keep newest N, Make report, Export spreadsheet | Run page Files and actions | 2 | done |
| Classic header | "Back to the new UI" button; "Open the classic UI" link in the new UI | Classic header; new UI settings menu | 2 (link: 1) | done (swapped with the switch-over, 5.0.0) |
| Wizard W:11992 (7 pages) | Goal, model cards, photos, training, samples and probes, extras, review | Train, Guided | 3 | done (4.94.0; seeds and estimates 4.95.0) |
| Train tab W:20884 (17 sections) | Every setting | Train, All settings (schema-driven) | 3 | done (4.84.0) |
| Train > Job | Config load/save/upload/download/reset, identity preset | Train: recipes, the config menu | 3 | done (config menu, identity preset 4.84.0; recipes 4.94.0) |
| DatasetPicker W:2553 | Per-dataset repeats, weight, trigger, kind, resolutions | Train > Dataset | 3 | done (4.84.0) |
| Train > Configuration race | Race setup | Train > Experiment | 3 | done (4.84.0) |
| Train > Probe noise check | Probe noise check | Train summary | 3 | done (4.94.0) |
| Train > Dataset | Scan dataset (Wizard: Check my photos) | Beside Trigger word; Guided's photo step | parity | done (4.105.0) |
| Train > Dataset | Analyse faces & preview crops | Beside Auto crops | parity | done (4.105.0) |
| Train > Likeness | Preview reference faces, Check body references, Preview region maps | Beside Face score model, the body settings, the loss weights | parity | done (4.105.0) |
| Train > Model | Download / verify model, Download now | Beside Model path and the file format | parity | done (4.105.0) |
| Train > Likeness | Probe prompt presets: pick, save, delete | Under each probe prompt | parity | done (4.105.0) |
| Train > Adapter | Block presets and one tick box per block (`lora_blocks`) | Under Blocks (empty = all) | parity | done (4.105.0) |
| Every path box (`path_field` W:5592) | Browse: the native dialog on this PC, the in-page server browser elsewhere | Beside each file/folder setting, Merge LoRAs rows, Add folder | parity | done (4.105.0) |
| Train > Training | Clean-end schedule presets (Slide, Slide Muon, Slide FT, H3 Image 40, H3 Image likeness) and readout | Under Clean-end share | parity | done (4.105.0) |
| Train > Training | Steps-to-epochs readout | Under Steps | parity | done (4.105.0) |
| Train > Training | Alpha vs rank note | Under Scale LR to alpha | parity | done (4.105.0) |
| Train > Previews | Sample size readout | Under the sample size settings | parity | done (4.105.0) |
| Train > Photos in a video dataset | Feed-forward only, Clear | Under Blocks photos train | parity | done (4.105.0) |
| Wizard W:13074 | Suggest prompts | Guided, the sample prompts step (asks before replacing typed prompts) | parity | done (4.105.0) |
| Wizard W:13308 | Racer count and "what differs" grid | Train > Experiment > Race configurations > Fill a grid | parity | done (4.105.0) |
| Train > Configuration race W:24444 | Race-length summary | Under the race editor | parity | done (4.105.0) |
| Train > Seed soup, Post-hoc EMA | Average finished LoRAs or checkpoints | Compare > Average | 4 | done (4.100.0) |
| Previous Runs | Identity, likeness, region sweeps, maps, probe images (ticked runs) | Compare | 4 | done (4.97.0; race configurations 4.101.0) |
| Previous Runs | Experiments, Your votes, Blind compare W:14014 | Compare | 4 | done (votes and blind 4.98.0; Experiments 4.100.0) |
| Previous Runs | Compare settings, Score sample folders | Compare | 4 | done (4.100.0) |
| Previous Runs | Model card (`modelcard_ui.py`) | Pick this file > Model card, Upload to Hugging Face | 4 | done (4.100.0) |
| Test LoRAs W:16083 | LoRA tests, results grid, Pick (relabel only today) | Compare > Test LoRAs; Pick this file | 4 | done (4.99.0) |
| Test LoRAs W:15915 | Intruder reduction, hand-off to the tester | Compare > Test LoRAs (Intruder reduction section) | parity | done (4.105.0) |
| Dataset tab W:8248 | Datasets, create, add folder, HF zip, upload, captions, refs | Datasets | 5 | done (4.103.0) |
| Dataset tab | Look consistency filter, Check dataset | Datasets | 5 | done (4.103.0) |
| Fleet W:19173 | Instance cards, menus, Render on this PC | GPUs > instances | 6 | done (4.104.0) |
| Fleet | Fleet queue and Add a run, split race | Runs > Queued (per instance); Train > Where to run | 6 | done (4.104.0) |
| Fleet | Automatic downloads, watches and events | GPUs > Automation | 6 | done (4.104.0) |
| Fleet | Past runs, compare (copy of Previous Runs) | Runs list and Compare (one copy) | 6 | done (4.104.0) |
| Fleet | Open WebUI (second browser tab) | Run page through the relay; instance card > Open the instance's WebUI | 6, parity | done (relay 4.104.0; link 4.105.0) |
| Fleet | A live vast.ai run the Fleet has no record of | Run page: an honest note pointing to GPUs (no classic link) | parity | done (4.105.0) |
| Rent GPUs V:1790 | Account, credit, spend, instances, machines lists, market, rent dialog | GPUs > Rent, Spend | 6 | done (4.104.0; the no-key note points to Settings > Keys since 4.105.0) |
| Send dialog V:2717 | Where, what goes up, after the run, cost | Train > Where to run and the summary | 6 | done (4.104.0) |
| Send dialog V:3031 | Hugging Face sign-in, my buckets, create a private bucket, save the default | Send dialog > bucket box | parity | done (4.105.0) |
| Help W:25923 | Manual (45 sections) | Help panel topics, Ctrl+K | 7 | done (4.102.0) |
| First visit W:25798 | Choose your look | First-run guide | 7 | done (4.102.0) |
| Settings | Hugging Face token, Civitai token, vast.ai key | Settings > Keys | 7 | done (4.102.0) |

## Overhaul (before 5.0.0)

The owner chose the "Rail" look on 2026-12-18 (`new-ui-overhaul-plan.md`): a left rail, larger text and controls, a
colour and an icon per section. One row per phase of that plan; the new UI does not become the default before all are
done and the owner has looked at them.

| Phase | What | Status |
| --- | --- | --- |
| 0 | The design guide gains the comfortable density, section tints and state fills; copied to `web/src/guide/` | done (4.129.2) |
| 1 | The frame: left rail in place of the top bar and the GPU strip, the comfortable density switched on | done (4.130.0) |
| 2 | Train, Guided: the path of steps, picture tiles, recommendation cards, the "Your run" ticket | done (4.131.0) |
| 3 | Train, All settings: the section strip, groups as tabs, setting tiles, drawn controls, "Find a setting" | done (4.132.0) |
| 4 | The run page (a band with a progress ring and key-number tiles, views as pills, newest pictures, charts side by side) and the Runs list (card rows, a ring for a running run) | done (4.133.0) |
| 5 | The other pages (Compare, Datasets, GPUs, Settings, Help, Search) at the new scale, same layout | Compare, Blind compare, Your votes and Test LoRAs done (4.134.0); Datasets, GPUs and vast.ai, Send and the folder browser done (4.135.0); Settings, the dialogs, toasts, help, search, first run and the viewer done (4.136.0) |
| 6 | Light theme and polish | Done: the light theme pass (4.143.0), the keyboard and screen-reader pass (4.144.0), the first-time pass over Guided (4.145.0), and the four new-UI pictures retaken at the 90% page size (no version of its own) |
| 7 | 5.0.0: the new UI becomes the default | done (5.0.0) |

## Routes and stored keys that must keep working

Kept or redirected when the classic UI goes: `/rz-image`, `/rz-video`, `/rz-blind/{token}` (pictures stay name-free),
`/rz-lora`, `/rz-likeness-xlsx`, `/rz-compare-xlsx`, `/rz-history-xlsx`, `/rz-job-zip`, `/rz-upload/{token}`,
`/rz-test-image`, `/rz-test-file`, `/assets`. Browser storage keys `rulz.theme` (the new UI reads it already),
`rulz.xaxis`. Not carried over (owner's choice, 4.109.0): `rulz.runon`, the classic footer's This PC / vast.ai pick;
the new UI has separate Start and Send to vast.ai buttons, so there is no choice for it to fill.
