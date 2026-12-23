# RulZ AI Trainer Optimizer: plan for the new look

Written 2026-12-20 against the RulZ Design Guide (GitHub copy `speedyrulz/RulZ-Design-Guide`, main of that day, with
*The new look in NiceGUI* from Model Library and Huggingface Manager). The app then: version **0.36.0**, a local web
page made with NiceGUI 4 (Quasar), its own `--rz-*` CSS variables in the compact look (a 48px top bar, 14px text,
Material icons, content 1280px wide at most), a tray icon on Windows. The preview ships in **0.39.0** (0.37.0 and
0.38.x went to fixes and speed work meanwhile).

**Status, 2026-12-23: the preview is built (steps 0 to 4).** Done differently from the plan below: the old frame stayed
in `ui/common.py` instead of a file of its own; the recent runs are kept in `settings.json` (`recent_runs`), not per
browser; the **Recommend settings** button stays in view under the inputs. Later: Lucide icons inside dialogs, chips
and folded sections (Material icons today). Waiting for the owner's OK: 1.0.0 and 1.1.0.

This is the seventh app and the third web app with a rail, after Model Library and Huggingface Manager. It reuses what
they built: the stylesheet scoped to `body.rz-new` and generated from `tokens.json`, the rail at 256 / 72px and the
phone bars, the page size by CSS `zoom` kept per browser, Lucide icons. Two things make it different:

- **It is one page with tabs** (`/` with Recommend, Runs, Ask AI, Knowledge, Settings), like Model Library, and the
  tabs already share one `AppState` (the scan, the recommendation, the open run, the ticked flaws and fixes).
- **Its work lives in the page, not in the server.** A recommendation, a copied run recipe with its Undo, the flaws
  and fixes you ticked, an AI answer and a question still waiting for one exist only in that browser tab. Model
  Library and Huggingface Manager reload the page to switch looks because their work runs on the server; here a
  reload would throw your work away. So this app switches **without a reload** (Proposal 1).

## What the app has today (nothing below is dropped)

| Where | What |
| --- | --- |
| Top bar | Logo and "AI Trainer Optimizer"; the version; the dark / light button |
| First start | **Choose your look** dialog (Dark or Light) |
| Tabs | **Recommend**, **Runs**, **Ask AI**, **Knowledge** (built when first opened), **Settings** |
| Recommend | **Model** (model, variant, the model's notes); **Dataset** (dataset folders, trigger word, **Scan folders**, the scan summary, caption checks with *Show files*, the trainer's dataset check with **Run the trainer's dataset check** / **Cancel**, framing counts, warnings, dataset rules); **Goals** (three toggles, GPU memory with **Detect**, base config); **Recommend settings**; **Recommended settings** (the table: setting, value, why, confidence, sources; *Your runs* lines; **Race these** on disputed rows with its dialog); **Your runs** (best run and why, up to five runs, **Use this run's recipe** with its dialog, **Undo**); **How to judge the checkpoints**; **Open questions** (**Ask an AI about this**); **Export** (job name, **Save YAML**, **Validate**, **Queue locally**, **Queue on vast.ai**, **Open RulZ AI Trainer**, the fleet's instances, the time and cost estimate, the output box) |
| Runs | **Find runs** (another folder, **Find runs**, the Run picker); **Live check** (**Reload run**, checked every minute); the run's card (likeness chart, **Your mark** Good / OK / Bad with **Clear**); **Race verdict**; **Did the fix work?**; **Best checkpoints** (probe images, **Copy to ComfyUI** with *Keep both / Replace / Cancel*); **Samples** (step picker, provider, **Ask AI to look at these samples**, its answer with **Add to my ticks**); **What the numbers show** (**Ask an AI why this happened**); **What do you see in the images?** (flaw ticks, **Propose fixes**); **Proposed fixes** (ticks, alternatives indented); **Export the next config** (the same buttons as Recommend's Export) |
| Ask AI | Provider, model; include the dataset summary / the recommendation / the run analysis; your question; *Context that will be sent*; **Ask**, the wait line, the answer |
| Knowledge | Model picker; the model's card; Facts; Character starting recipe; Steps; Adjustments by dataset and goal; How to evaluate; Known flaws and fixes; Open questions; Sources; where the knowledge is thin |
| Settings | **RulZ AI Trainer** (folder, **Check**); **AI helper** (default provider, model); **Folders** (export folder, extra run folders); **Knowledge base** (**Reload knowledge**); **Save settings** |
| Dialogs | Race these, Use this run's recipe, Copy to ComfyUI, Send samples to the AI, the picture viewer, replace-file confirms |
| Tray | Open in browser, Open log, Quit (asks while an AI question or a queued run is being sent) |

## How the rollout works (the same for every app)

| Stage | Version | What the user sees |
| --- | --- | --- |
| Preview | **0.39.0**, then 0.40.0… as it changes | The old UI is the default. **Try the new UI** in the top bar, left of the dark / light button, opens the new one; its Settings has **Back to the old UI**. |
| New UI is the default | **1.0.0** (after you OK it) | The new UI opens by default. The button goes the other way: **Use the old UI**. |
| Old UI removed | 1.1.0 (when you say so) | The old UI, its button, its settings key and every file only it uses are deleted. |

- 1.0.0 is "one up" from 0.x, and the app's first 1.0.
- The choice is kept in `settings.json` as `ui: "new"` (left out while it is `"old"`), so every browser tab and the
  next start agree. At 1.0.0 the app reads a new key instead, so everyone lands on the new UI once.
- **Switching happens in place** (Proposal 1): nothing is reloaded, so the recommendation, the open run, your ticks,
  the AI answer and a question still waiting stay as they are. Other open tabs switch at their next load.
- Both UIs use the same pages' code and the same `AppState`, so every action behaves the same in both.

## Step 0: make the frame swappable (no visible change)

- `common.build_main_page()` builds the tab panels once, as today, and **both frames** around them: the old top bar
  and tab strip (today's code, moved unchanged into `ui/old_frame.py`), and the new rail and page header
  (`ui/new/frame.py`). Only one is shown. Both drive the same `ui.tabs` value, so `state.goto("advisor")` and the
  "Ask an AI about this" buttons keep working.
- Switching hides one frame, shows the other and sets `rz-new` on `<body>`. The new stylesheet is added to every page
  (it is scoped to `body.rz-new`, so it does nothing in the old look); `PageLook` and the chart colours follow as
  they do for dark / light today.
- Where a page needs a different arrangement in the new look (Recommend's two columns, Runs' view tabs), it is built
  into containers that both looks share and only CSS moves them; no page is built twice.
- The old look's stylesheet (`theme.CSS`) is not touched; a test pins its SHA-256 to 0.36.0's.
- Every existing test passes (the UI tests use NiceGUI's `user_simulation`).

## Step 1: tokens and page size (`ui/new/style.py`, `ui/design/tokens.json`)

- The guide's `tokens.json` (with `SOURCE.md`), and the new look's CSS generated from it at start, as in Model
  Library: the `--rz-*` names point at the `comfortable-*` values in both themes; Quasar's `--q-primary` and friends
  follow.
- Type: 16px body, 14px captions (nothing under 14px), 22–34px titles; heights 40 / 48 / 58px; radii 10 / 12 / 16.
- **Page size**: `zoom` on `<html>`, 75% to 110% in 5% steps, **90%** by default, kept per browser (`localStorage`,
  `rulz-optimizer.zoom`) and stored only when it is not 90%; set by a script in `<head>` before the page is drawn,
  applied only while `body.rz-new` is set. The focus ring stays two screen pixels.

## Step 2: the controls

Quasar's controls get the new sizes through CSS scoped to the new look, as in Model Library and Huggingface Manager:
buttons 40 / 48px, one solid primary per view, fields 48px (56px for the selects you can type in), toggles,
checkboxes, chips 40px, menus radius 12, dialogs radius 16, toasts at the bottom right. The settings table (an HTML
table of its own) gets 16px text, 52px rows at least, `panel-2` headers and the confidence chips at 32px. The likeness
chart keeps ECharts and takes the token colours. Focus only from the keyboard; a *Skip to the page* link first.

## Step 3: the frame and the places

```
┌──────────────────────┬──────────────────────────────────────────────────────────────────────────────┐
│ R  AI Trainer        │ Recommend                                   [Open RulZ AI Trainer]           │
│    Optimizer         │ Z-Image · 42 images · trigger "elena" · 16 GB                                │
│                      ├────────────────────────────┬─────────────────────────────────────────────────┤
│ ⚙ Recommend          │ 1 Model                    │ Recommended settings          [Save YAML] [⋯]   │
│ 〰 Runs               │   Z-Image ▾   Variant ▾    │ SETTING     VALUE   WHY                  CONF.  │
│ ✦ Ask AI             │ 2 Dataset                  │ rank        16      Faces need …   Confirmed    │
│ ▤ Knowledge          │   F:\…\elena   [Scan]      │ lr          1e-4    …              Disputed ⇄   │
│                      │   42 images · 3 warnings   │ …                                               │
│ RECENT RUNS          │ 3 Goals                    │                                                 │
│ ◷ elena_v3           │   Likeness ▣ Flexible ▢    │ Your runs · Best: elena_v3 (marked Good)        │
│ ◷ elena_v2           │   GPU 16 GB  [Detect]      │ Export: job elena_v4 · ~1 h 40 min locally      │
│                      │                            │                                                 │
│ ◔ Asking Claude Code │ [Recommend settings]       │                                                 │
│   1:42               │                            │                                                 │
│ ● Trainer 4.150      │                            │                                                 │
│ ☾  ⚙                 │                            │                                                 │
└──────────────────────┴────────────────────────────┴─────────────────────────────────────────────────┘
```

- **Rail**, 256px at 1240px and wider, 72px from 700 to 1239px, a top bar and a bottom bar under 700px, as in Model
  Library: the R mark with **AI Trainer Optimizer**; the places **Recommend**, **Runs**, **Ask AI**, **Knowledge**
  (Proposal 2); **Recent runs** (Proposal 3); the **running card** (Proposal 4); the **trainer card** (Proposal 5);
  the foot: theme and **Settings**.
- **PageHeader** on every place: title, one line under it, the page's actions at the right.
  - **Recommend** (Proposal 6): title "Recommend"; under it the model, the image count, the trigger word and the GPU
    memory once they are set; action **Open RulZ AI Trainer**. Below, two columns at 1240px and wider: the inputs
    (Model, Dataset, Goals as numbered steps, then **Recommend settings**, the one primary) in a sticky column 380px
    wide (340px under 1456px), and the results at the right (Recommended settings, Your runs, How to judge, Open
    questions, Export). Under 1240px they stack as today. Before the first recommendation the right column shows an
    empty state that says what to fill in.
  - **Export** sits at the top of the results as a bar (job name, **Save YAML**, **Validate**, **Queue locally**,
    **Queue on vast.ai**, the estimate) so it is not at the bottom of a long table.
  - **Runs** (Proposal 7): title = the open run's job name, under it the model, steps, finished or running, and its
    age; actions **Your mark** (Good / OK / Bad as a segmented control, Clear in its menu), **Reload run** and
    **Find runs** (opens the folder field and the run picker in a 480px side panel). View tabs: **Overview** (Live
    check, the chart, Race verdict, Did the fix work?, Best checkpoints), **Samples**, **Fix it** (What the numbers
    show, What do you see, Proposed fixes, Export the next config, whose **Save YAML** is the primary). With no run
    open, the page is the run list as an empty state with **Find runs**.
  - **Ask AI**: title "Ask AI"; under it the provider and model; the question and the three "include" switches at the
    top, **Ask** as the primary, the answer below; *Context that will be sent* stays folded.
  - **Knowledge**: title = the model's name, the model picker and "updated …" under it; the sections as today with an
    **On this page** list in a sticky column at the right at 1456px and wider (Proposal 8).
  - **Settings**: a page from the foot, with a tile per section that scrolls to it: RulZ AI Trainer, AI helper,
    Folders, Knowledge base, and the new **Appearance** (light or dark, page size 75% to 110%, **Back to the old UI**).
    **Save settings** stays the primary; Appearance applies at once, as the theme button does today.
- **Dialogs** keep their content and get the new controls.
- **Short confirmations** (Saved, Validated, Copied to ComfyUI) become toasts at the bottom right.
- **Help**: none today, and none added; the README and the wiki stay the help.

## Step 4: check it

- The old UI unchanged: its stylesheet pinned, every existing test passing.
- New tests (`user_simulation`, a fake trainer folder and fake runs from `tests/fixtures`): the switch both ways keeps
  `AppState` (a recommendation, an open run, ticked fixes, the AI answer) and the open place; the setting is written
  only for "new"; the rail's places drive the tabs, and `goto("advisor")` still works; Recent runs fill, open a run and
  mark the current one; the running card for a scan, an AI question and a queue, and its click; the trainer card's
  three states; Recommend's two columns and the empty state; Runs' view tabs, the header's mark and Find runs panel;
  Knowledge's list; Settings' Appearance; the page size stored only when not 90; the old stylesheet's SHA-256.
- In a real browser, both themes, at 1280, 1440 and 1920px wide and at 390 × 844, with the test fixtures and a demo
  knowledge base: never your own runs or datasets, no AI helper called, no paths with your user name in screenshots.

## Releases

- **0.39.0**: the preview. README section *The new look (preview)* with a screenshot, Lucide's ISC notice, the wiki's
  Trainer-Optimizer page (version line and a short section), the catalog synced.
- **0.40.0…**: your feedback from trying it.
- **1.0.0**: after your OK. The new UI is the default, the button reads **Use the old UI**, the README and its
  screenshots show the new look.
- **1.1.0**: when you say so. Delete `ui/old_frame.py`, the old top bar and tab strip, the old CSS, the switch and its
  settings key, and the old screenshots.
- **Design guide**, with 0.39.0: add the app to the NiceGUI row's "new look", and record switching in place for an app
  whose work lives in the page, and the inputs-beside-results layout if you OK them.

## Proposals

1. **Switch in place, without a reload.** Both frames are built with the page and one is hidden; switching swaps them
   and the stylesheet's class. Your recommendation, open run, ticks, copied recipe and a waiting AI question survive.
   (Model Library and Huggingface Manager reload, because their work runs on the server; here it lives in the page.)
2. **Four places: Recommend, Runs, Ask AI, Knowledge**, with the full rail (names shown). Settings moves to the
   rail's foot.
3. **Recent runs in the rail**: the last five runs you opened, one click to open each on Runs; the open one is marked
   current. Full rail only, as Huggingface Manager's Pinned. (Kept per browser.)
4. **A running card** for what this page is waiting for: a folder scan, the trainer's dataset check (with its
   progress), an AI question (with the time it has waited), a validate or a queue. Several: "2 running" and the
   newest. A click goes to the place where it runs; there is no Activity panel, because nothing here runs without
   the page. Nothing waiting: the card is left out.
5. **A trainer card** under it: "RulZ AI Trainer 4.150" when it is found, "WebUI running" when port 7870 answers, or
   "Trainer not found" with a link to Settings. It is read at start and when Settings is saved, and the WebUI every
   30 seconds while the page is open.
6. **Recommend in two columns**: the inputs as numbered steps in a sticky 380px column, the results at the right,
   and Export as a bar at the top of the results instead of a card at the bottom.
7. **Runs gets view tabs** (Overview, Samples, Fix it) and a page header with the run's name, your mark and Reload;
   Find runs moves into a side panel. Today it is one long page.
8. **Knowledge gets an *On this page* list** at 1456px and wider.
9. **Lucide icons everywhere**: in the frame, the page headers and every section title (`common.section()` is one
   function, so its ~30 icons change in one place); the icons inside dialogs and chips follow later.
10. **Page size per browser** (localStorage); the look (old/new) in `settings.json`.
11. **Versions:** 0.39.0 preview, 1.0.0 default, 1.1.0 removal.
