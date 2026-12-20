# RulZ Model Library: plan for the new look

Written 2026-12-19 against the RulZ Design Guide (GitHub copy `speedyrulz/RulZ-Design-Guide`, main of that day, with
the page-size rule and the PySide6 notes). The app then: version **0.11.1**, a local web page made with NiceGUI 4
(Quasar), its own `--rz-*` CSS variables in the compact look (a top bar of about 60px, 14px text, Material icons), a tray icon
on Windows. The preview ships in **0.12.0**.

This is the fourth app after Image Tournament (WinForms), Image Grid (WPF) and Pose and Body Match (PySide6), and the
first with **several places**: the guide's full rail (256px, with names) has not been built in any app yet, only the
72px rail of a one-screen app. It is also the first redesigned **web** app after the Trainer, so it can follow the
Trainer's new UI closely: `data-density="comfortable"`, the page size with the browser's `zoom`, kept per browser.

## What the app has today (nothing below is dropped)

| Where | What |
| --- | --- |
| Top bar | Mark, "AI TOOLS SUITE / Model Library"; the search ("Search models, base model, path…"); **Rescan** (primary); **Hash all** / **Pause**; theme; Settings |
| Under the top bar | The progress strip (scan, hashing, re-check, Civitai lookup, a file action, with **Cancel** for a copy); the result card of the last file action (**Hash the original again**, **Rescan that source**, **Dismiss**); notices (settings file problems with a backup, index rebuilt or not, notes file problems) |
| Tabs | **Library**, **Inbox** (only when the Downloads inbox is on; count badge), **Duplicates** (badge), **Problems** (badge), **Space**, **Runs** (when the Trainer's run history is found), **Holding** (badge), **Settings** |
| Library | Filter chips with counts (source, kind, flags, From a RulZ run, Favourites, tags, Never used, Update available), the base-model list, totals line, **Check a workflow**, **Export CSV**; the sortable table; the detail panel: name, badges, size and date, **Open folder**, **Copy path**, **Rename**, **Move**, **Delete**, path, SHA-256, header keys, Civitai (look up, trigger words with copy, update available), Hugging Face cache, linked run, preview pictures with a large view, used by workflows, star, tags, note, pickle findings |
| Inbox | Finished downloads with size, name, destination (source and subfolder), side files, reasons; **Move ticked**, **Check now**, **Waiting for downloads to finish** |
| Duplicates | Groups by SHA-256, biggest waste first; **Keep one copy of each** (rule picker, batch dialog) |
| Problems | Damaged?, Changed on disk (**Hash again**, **Accept the new contents**), Copies differ, Hash mismatch |
| Space | Total; by source, kind and base model with bars; the 20 biggest files; duplicates' waste; what **Empty all** frees |
| Runs | Trainer runs with several saved files: epochs in step order with pictures; tick the ones to keep; **Move the others to Holding** |
| Holding | Deleted and moved-away files: original path, size, removal date; **Restore**, **Empty**, **Empty all**, search; **History** (last 500 actions) |
| Settings | Folders to scan (switch, Rescan, Remove, **Detect folders**, Add folder), Workflow folders, WSL distro, Hashing and Civitai (auto hash, lookups, previews, update check, **Check for updates now**), Deleted files (days), Disk health re-check, Downloads inbox, Index (**Rebuild index**), Appearance (theme) |
| Dialogs | Rename, Move (plan), Delete, batch move to Holding, Keep one copy, Check a workflow, the picture viewer, confirms |

## How the rollout works (the same for every app)

| Stage | Version | What the user sees |
| --- | --- | --- |
| Preview | **0.12.0**, then 0.13.0… as it changes | The old UI is the default. **Try the new UI** in the top bar, left of **Rescan**, opens the new one; its Settings page has **Back to the old UI**. |
| New UI is the default | **1.0.0** (after you OK it) | The new UI opens by default. The button goes the other way: **Use the old UI**. |
| Old UI removed | 1.1.0 (when you say so) | The old UI, its button, its settings key and every file only it uses are deleted. |

- 1.0.0 is "one up" from 0.x. It also makes this the app's first 1.0.
- The choice is kept in `settings.json` as `ui: "new"` (left out while it is `"old"`), so every browser tab and the
  next start agree. At 1.0.0 the app reads a new key instead, so everyone lands on the new UI once.
- **Switching redraws the page** (a web page cannot swap its frame in place as cheaply as a Qt window). Nothing is
  lost: scans, hashing, Civitai lookups, file actions and batches run in the server and carry on; the page comes back
  on the same place, with the same search, filters, sort and selected file (kept for the tab in
  `app.storage.tab` before the redraw). Every open browser tab follows within a second (the 1-second poll already
  redraws on a change).
- Both UIs use the same `service` and the same tab classes, so every action behaves the same in both.

## Step 0: make the UI swappable (no visible change)

`app_page.py` builds the top bar, the progress strip, the notices, the tabs and the panels in one `build()`, mixed
with the polling. Split it:

- `ui/app_page.py` keeps the page state and everything that is not layout: the poll, search, the badges' counts,
  notices, the result of a file action, the tab classes it creates. It talks to a `UiLayout` (`ui/layout.py`): build the
  frame, show progress, show a count, go to a place, show a result or a notice.
- `ui/old/layout.py`: the old top bar, progress strip and tabs, moved without changes, plus **Try the new UI**.
- `ui/new/…`: the new frame (below).
- The tab classes stay where they are and build their content into whatever container the layout gives them. Where a
  tab needs a different arrangement in the new look, it gets an `apply_look(new)`-style branch, not a copy.
- The 77 existing test files (NiceGUI's `user_simulation`) must still pass, and the old UI must look and act exactly
  as 0.11.1.

## Step 1: tokens (`ui/theme.py`, `ui/design/tokens.json`)

- Add `ui/design/tokens.json`, the guide's current copy (with `SOURCE.md` saying where from), and generate the new
  look's CSS from it at start: the `--rz-*` names keep working, and under `html[data-density="comfortable"]` they
  point at the `comfortable-*` values (bg, panel, panel-2, hover, border, border-strong, text, body, muted, faint,
  accent, accent-soft, danger-*, ok, warn) in both themes. Quasar's `--q-primary` and friends follow.
- Type: 16px body, 14px captions (nothing under 14px), 22–28px titles, Segoe UI Variable Text and Display; heights
  40 / 48 / 58px; radii 10 / 12 / 16 / 18. The old look's CSS is not touched.
- **Page size** like the Trainer: `zoom` on the page root, 75% to 110% in 5% steps, **90%** by default, kept **per
  browser** (`localStorage`, `rulz-model-library.zoom`) and only when it is not 90%. The focus ring widens so it stays
  two screen pixels when drawn smaller than 100%.

## Step 2: the controls (`ui/new/style.css`, `ui/new/controls.py`)

Quasar draws the controls, so most of the work is CSS over its classes, scoped to the new look:

- **Buttons** (`q-btn`): 40 / 48 / 58px, radius 10 / 12, label 16px 600; primary solid `accent` with the glow, darker
  on hover in dark; secondary on panel-2 with a border; ghost; danger on `danger-bg`. A disabled primary uses the
  accent-disabled colours.
- **Inputs, selects, the search** (`q-field`): 48px, radius 12, `border-strong` edge, hover `muted`, focus a 2px
  `accent` ring. Number fields in Settings become steppers (− value +).
- **Toggles** 44 × 24, **checkboxes** 22px radius 6 with a stroke-3 tick, **chips** 40px with counts, **badges** with
  16px icons, **tables** with 52px rows and `border-strong` focus, **dialogs** radius 16 with `shadow-dialog`,
  **menus** radius 12.
- **Focus** only from the keyboard (`:focus-visible`), never at start. A *Skip to the page* link is the first Tab stop.
- **Icons:** Lucide 0.544.0 (the guide's set) instead of Material in the new frame and the controls it adds: a small
  `lucide(name)` helper that writes the inline SVG, stroke 2, 20px in buttons, 24px in the rail. Lucide's ISC notice
  goes in the README's licence section. The tab contents keep their Material icons in 0.12.0 where they are deep in a
  tab (a Proposal below).

## Step 3: the frame and the places

The guide allows **up to five places**, and the app has seven tabs and Settings. Settings goes to the rail's foot, as
the guide says. The six other tabs become **five places** (Proposal 1):

| Place | Icon | What is on it |
| --- | --- | --- |
| **Library** | `library` | the Library tab, and **Check a workflow** |
| **Inbox** | `download` | the Inbox tab; the place only shows while the Downloads inbox is on; count badge |
| **Clean up** | `sparkles` | ViewTabs with counts: **Duplicates**, **Problems**, **Runs** (when found). A count badge for the problems |
| **Space** | `pie-chart` | the Space tab |
| **Holding** | `archive` | the Holding tab, with **History** as its second ViewTab; count badge |

```
┌──────────────────────┬─────────────────────────────────────────────────────────────────────┐
│ R  Model Library     │ Library                                    [Rescan] [Hash all]      │
│                      │ 1,204 files · 1.9 TB · 1,180 hashed · 41 GB in duplicates           │
│ ▣ Library            ├──────────────────────────────────────────────────────┬──────────────┤
│ ↓ Inbox          3   │ [ComfyUI models 812] [LLM 41] [LoRA 640] … ▾ base    │ portrait-…   │
│ ✦ Clean up       2   │ ┌──────────────────────────────────────────────────┐ │ LoRA · Hashed│
│ ◔ Space              │ │ NAME          KIND   BASE MODEL   SIZE  SOURCE …  │ │ [Open folder]│
│ ▤ Holding        1   │ │ film-grain…   LoRA   qwen_image   444 KB ComfyUI  │ │ [Rename]…    │
│                      │ │ …                                                 │ │ Path, SHA,   │
│ ◔ Hashing 312 of 900 │ └──────────────────────────────────────────────────┘ │ Civitai…     │
│   [Pause]            │                                                      │ (380px)      │
│ ▮ C: 210 GB free     │                                                      │              │
│ ⌕ Search  Ctrl+K     │                                                      │              │
│ ? ☾ ⚙                │                                                      │              │
└──────────────────────┴──────────────────────────────────────────────────────┴──────────────┘
```

- **Rail**, 256px at 1240px and wider, 72px from 700 to 1239px (icons with tooltips), and under 700px a 48px top bar
  with the places in a bottom bar, as the guide draws it. From the top: the R mark (34px) with **Model Library**; the
  five places with their count badges; the **running card**; the **disk meters**; **Search**; the foot with Help, the
  theme and Settings.
- **Running card** (Proposal 2) replaces the progress strip: what runs now (Scanning, Hashing 312 of 900, Re-checking,
  Looking up on Civitai, Moving 3 files), a ring or a bar, and **Pause** / **Cancel** where the job has them. It is a
  link to where the job shows (Library for a scan or hashing, the batch dialog for a batch). Nothing running: the card
  is left out.
- **Disk meters** (Proposal 3): one slim meter per drive that holds a turned-on folder (C:, F:, WSL), free space in
  words. The guide gives meters to apps that fill the disk; this one moves and copies big files.
- **Search** moves from the top bar into the rail (the guide's place), with Ctrl+K. It searches the Library as today;
  typing on another place switches to Library.
- **PageHeader** on every place: the title, one line under it (Library: the totals line; Clean up: "41 GB in
  duplicates · 2 problems"; Holding: "Empty all would free 12 GB"), and at the right the place's actions. Library:
  **Rescan** (primary) and **Hash all** / **Pause** (Proposal 4), then **Check a workflow** and **Export CSV** in a
  **…** menu.
- **Library**: the filter Chips with counts beside the title's line, the base-model list and the tag filter in a
  **Filters** row; the table at the full width; the **detail panel** as the guide's summary beside the work: 380px
  (340px under 1456px), its own scroll, folded groups for the long parts (*Header keys*, *Pickle findings*, *Used by*)
  with a one-line summary each. Under 1240px it becomes a sheet from the right.
- **The result of a file action** and the **notices** become cards at the top of the page they concern, with the same
  buttons; short confirmations (Copied the path) become **toasts** at the bottom right.
- **Settings** is the page the foot's gear opens (it is too long for a side panel). It follows *Set something up,
  every option*: a strip of section tiles (Folders, Workflows, Hashing and Civitai, Deleted files, Disk health,
  Downloads inbox, Index, Appearance), each section a card of SettingTiles. **Appearance** gets the theme, the
  **page size** (a slider 75% to 110%) and **Back to the old UI**. Every setting and its saving stay as they are.
- **Help** opens as a side panel up to 480px over the page: what each place is for, how Holding keeps files safe, what
  the flags mean (Damaged?, Changed on disk, Copies differ, Unsafe pickle), the keys.
- **Dialogs** keep their content and get the new controls: Rename, Move, Delete, the batch dialog, Keep one copy,
  Check a workflow, the picture viewer.
- **Empty states** say what to do: no folders → **Detect folders** / **Add a folder**; nothing in Holding → "Deleted
  files wait here for N days"; no duplicates → "No two files have the same contents".

## Step 4: check it

- The old UI unchanged: its page's HTML classes and CSS are the same as 0.11.1, and every existing test passes.
- New tests (NiceGUI `user_simulation`): the switch keeps the place, search, filters and the selected file; the five
  places and their badges; Clean up's ViewTabs; the running card for a scan, hashing and a batch with Pause and
  Cancel; the page size stored only when not 90; Settings' Back to the old UI; the Inbox place hidden while the inbox
  is off; the detail sheet under 1240px.
- The guide's accessibility pass in a real browser, both themes, at 1280, 1440 and 1920px wide and at 390 × 844:
  contrast, focus, keyboard only, nothing cut off or overlapping, no sideways scroll. With demo folders and drawn
  files, never real model files of yours in the screenshots, and no paths with your user name.

## Releases

- **0.12.0**: the preview. README section *The new look (preview)* with a screenshot, Lucide's ISC notice, the wiki
  page's version line and a short section, the catalog synced.
- **0.13.0…**: your feedback from trying it.
- **1.0.0**: after your OK. The new UI is the default, the button reads **Use the old UI**, README and screenshots
  show the new look.
- **1.1.0**: when you say so. Delete `ui/old/`, the old CSS, the top bar, the switch and its settings key, and the old
  screenshots.
- **Design guide**, with 0.12.0: add the app to the NiceGUI row of "One look in every app", and record how the full
  rail (places, running card, meters) and the page size were built in NiceGUI, so *Not designed yet* can drop the
  rail with labels for the web.

## Proposals (need your OK)

1. **Five places:** Library, Inbox, **Clean up** (Duplicates, Problems and Runs as ViewTabs), Space, Holding.
   Settings moves to the rail's foot. (The other way to fit five: Problems as a filter of Library, and Runs inside
   Holding's ViewTabs. I think "Clean up" is easier to find: all three are about files to remove or fix.)
2. **The running card replaces the progress strip** under the top bar: it shows scans, hashing, re-checks, Civitai
   lookups and file actions in the rail on every place, with Pause and Cancel.
3. **Disk meters in the rail** for each drive with a turned-on folder (free space). The app reads free space only for
   those drives, once a minute.
4. **Rescan and Hash all move into the Library's PageHeader** (they are still reachable from every place through the
   running card's link and the Library place). Rescan stays the one primary button.
5. **The Library's detail panel becomes the 380px panel beside the table**, with the long parts folded, and a sheet
   from the right under 1240px.
6. **Settings becomes a full page with section tiles** (not a side panel: it has ten sections). The page size and Back
   to the old UI go in its Appearance section.
7. **Search moves into the rail** with Ctrl+K, as the guide places it.
8. **Lucide icons in the new frame and controls**; the icons inside the tab contents follow in 0.13.0 so this release
   stays reviewable.
9. **Page size per browser** (localStorage), as the guide says for a web app; the look (old/new) in `settings.json`
   for every browser.
10. **Versions:** 0.12.0 preview, 1.0.0 default, 1.1.0 removal.

## What 0.12.0 built (you OK'd the proposals on 2026-12-19)

All ten proposals are in 0.12.0. Where the build differs from the steps above:

- **Step 0:** the old look's frame stayed in `ui/app_page.py` as `_build_old()` instead of moving to `ui/old/`, so
  0.11.1's code is unchanged line for line; 1.1.0 deletes that method. The new look is in `ui/new/` (`frame.py`,
  `style.py`, `icons.py`). The tab classes are made once and drawn by either frame.
- **Step 1:** the colours are generated from `ui/design/tokens.json` when the app starts; every rule is scoped to
  `body.rz-new`, and a test pins the old look's stylesheet to 0.11.1's.
- **Step 3:** Holding keeps **History** as its button (not a second view tab). Settings keeps its cards (restyled), with
  the section tiles above them; the cards did not become SettingTiles. In the detail panel only *Header metadata* is
  folded (*Used by* already shows at most a few lines). The empty states keep their 0.11.1 words.
- **Not in 0.12.0:** the Lucide icons inside the pages' content (Proposal 8: 0.13.0), and the accessibility pass with a
  screen reader. Checked in a browser: 1280, 1440 and 390 x 844, dark and light, page size 90% and 110%.
