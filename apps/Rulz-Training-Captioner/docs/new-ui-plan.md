# Rulz Training Captioner: plan for the new look

> Built in 2.4.0. This is the plan as it was written; [What 2.4.0 built](#what-240-built) lists the differences.

Written 2026-12-19 against the RulZ Design Guide (GitHub copy `speedyrulz/RulZ-Design-Guide`, main of that day, with
*The new look in PySide6* from Pose and Body Match). The app then: version **2.3.0** (from its tags, as
`.claude/ship.json` says), Python + PySide6, Windows. Its look is older than the guide's compact look: its own palette
in `captioner/theme.py` (black and red, or white and red), Qt's Fusion style, a menu bar, a toolbar and docks. It has
no `tokens.json` and no owner-drawn controls. The preview ships in **2.4.0**.

This is the sixth app, and the second PySide6 app after Pose and Body Match 0.2.0. It can reuse what Pose and Body
Match built in Qt: the density switch, the 72px rail, the side panels, the page size and the owner-drawn controls.
What is new here: the app starts from its own palette, not from the guide's tokens, and it has a menu bar of about 30
commands that the new look must keep within reach.

## What the app has today (nothing below is dropped)

| Where | What |
| --- | --- |
| Menu bar | **File**: Add Images (Ctrl+O), Add Folder (Ctrl+Shift+O), Add Folder with subfolders, Export dataset, Send folder to RulZ AI Trainer, Remove Selected (Del), Clear List, Exit. **Edit**: Undo (Ctrl+Z), Redo (Ctrl+Y), Find and Replace (Ctrl+H), Add Text to Captions, Remove banned words, Mark Selected as Checked. **Captions**: Caption All (Ctrl+Enter), Caption Selected (Ctrl+Shift+Enter), Re-caption flagged, Stop (Esc), Compare prompts, Folder settings. **Server**: Start Servers, Stop Servers, Settings (Ctrl+,), Caption on vast.ai, vast.ai runs, Favorite / Ignore this vast.ai machine. **View**: Preview, Tags and words, Log, Light mode |
| Toolbar | Logo; Add Images, Add Folder, Remove Selected; **Caption All** (primary), Caption Selected, Stop; Settings; **Show** (All, Missing captions, Captioned, Needs review, Failed); Search captions / names; Thumbnails slider (96 to 256) |
| Left dock: Captioning Prompt | Saved prompts list; System prompt; User message; the placeholders hint; Save, Save As, Delete, Preview; Output: Trigger word, Caption prefix, Caption suffix; Skip images that already have a caption |
| Centre: the grid | A card per image or clip: thumbnail (clip mark), file name, the amber **!** and its reason, an editable caption box under it. Space or double-click opens Preview; right-click: Preview, Caption selected, Compare prompts, Export selected, Clear caption(s), Mark as checked, Show in Explorer, Remove from list. Drag and drop of files and folders |
| Right dock: Tags and words (hidden) | Tags or words with counts; click to filter the grid; Clear, Rename, Delete |
| Bottom dock: Log (hidden) | The servers' and the runs' log |
| Status bar | "120 images · 80 captioned · 40 missing · 3 to review · showing 40"; the run's progress bar; messages from runs and vast.ai |
| Windows and dialogs | Preview (image or clip frames, caption, findings; Page Up / Down, Ctrl+Enter); Settings (tabs: Backend, GPUs, Generation, Video clips, Caption check, vast.ai machines); Caption on vast.ai; vast.ai runs; Compare prompts; Export dataset; Folder settings; Find and Replace / Add Text; Remove banned words; Re-caption flagged; Preview placeholders; Choose your look; confirm and message boxes |
| Background | Send to (hand-overs from other RulZ apps), the local llama-servers, vast.ai runs that outlive the app |

## How the rollout works (the same for every app)

| Stage | Version | What the user sees |
| --- | --- | --- |
| Preview | **2.4.0**, then 2.5.0… as it changes | The old UI is the default. **Try the new UI** at the right end of the toolbar opens the new one; its Settings panel has **Back to the old UI**. |
| New UI is the default | **3.0.0** (after you OK it) | The new UI opens by default. The button goes the other way: **Use the old UI**. |
| Old UI removed | 3.1.0 (when you say so) | The old UI, its button, its settings key and every file only it uses are deleted. |

- The choice is kept in `settings.json` as `"ui": "new" | "old"`. At 3.0.0 the app reads a new key instead, so
  everyone lands on the new UI once, and after that their choice sticks again.
- Switching is live: no restart. The list, the selection, the filter and search, the prompt being edited, a caption
  being typed, a captioning run, a vast.ai run, the servers and an open Preview all stay as they are.
- Both UIs drive the same model, engines, caption check, undo history and dialogs' logic, so the captions written are
  the same in both. Nothing about captioning changes in this redesign.

## Step 0: make the UI swappable (no visible change)

`main_window.py` (1,800 lines) holds both the work (adding, captioning, undo, vast.ai, Send to) and the building of
the menu bar, toolbar, docks and status bar. Split them so one UI can be deleted later:

- The actions (`a_add`, `a_cap_all`, `a_stop`…) stay in `main_window.py` with their shortcuts and their enabled
  state. Both UIs show the same `QAction`s, so a shortcut, a greyed command and its tooltip are the same in both.
- `ui/old/`: the menu bar, toolbar, docks and status bar, moved without changes, plus **Try the new UI**.
- `ui/new/`: the rail, the page header, the command bar, the prompt panel, the side panels and the status line.
- The widgets that hold state (the grid, the prompt fields, the tags panel, the log) are made once and moved between
  the two frames, as in Pose and Body Match. Their signals and the code that reads them do not change.
- The tests (pytest, offscreen) must still pass, and the old UI must look and act exactly as 2.3.0.

## Step 1: tokens and the theme (`design/tokens.json`, `theme.py`)

- Add the guide's `tokens.json` (`captioner/design/tokens.json`, with a `SOURCE.md` naming the guide's commit).
- The **old look keeps its own palette** (`PALETTES` in `theme.py`) unchanged: its colours differ a little from the
  guide's compact tokens, and changing them is not part of this work. A test pins the old palette and stylesheet.
- The new look builds its palette and stylesheet from the `comfortable-*` tokens, in a new `ui/new/style.py`, as Pose
  and Body Match's density switch does: code asks for plain names (`bg`, `panel`, `control-md`…), and in the new look
  they point at the comfortable values. Sizes in points at 0.75 (16px = 12pt); nothing under 14px.
- **Page size** 75% to 110% in 5% steps, 90% at first, as in Pose and Body Match: every token size times the page
  size, the stylesheet built again, layouts given their 100% margins times the size. Stored as `page_size` only when
  it is not 90. The thumbnails keep their own slider and are drawn at the screen's real pixels.

## Step 2: the controls

The app has no owner-drawn controls today. Copy Pose and Body Match's `widgets.py` (Button, IconButton, Badge, Chip,
Switch, Checkbox, ProgressBar, the stepper) into `captioner/ui/new/widgets.py`, with its Lucide 0.544.0 icons, and use
them in the new frame only:

- **Buttons** 40 / 48 / 58px, radius 10 / 12: one primary per view (**Caption all**), secondary, ghost, danger.
- **Inputs** 48px on `comfortable-panel`, radius 12; the prompt boxes radius 12 with 16px text.
- **Chips** 40px for the filter, with counts. **Switches** for on / off settings (Skip captioned, Light mode).
- **Dialogs** keep Qt's widgets but get the new stylesheet: radius 16, title 22px, 48px fields and buttons.

## Step 3: the frame and layout

The app is **one screen**: a list of images and their captions, with the prompt beside it. So, as in Pose and Body
Match, it gets the **72px icon rail** at every width and no list of places. The menu bar goes: its commands move to the
page header, a command bar over the grid and "More" menus, and every shortcut stays.

```
┌────┬─────────────────────────────────────────────────────────────────────────────────┐
│ R  │ Captions                        [+ Add ▾] [Export ▾] [vast.ai ▾] [▶ Caption all ▾] │
│    │ 120 images · 80 captioned · 40 missing · 3 to review                             │
│ ◔  ├──────────────────────┬──────────────────────────────────────────────────────────┤
│    │ Prompt               │ (All 120) (Missing 40) (Captioned 80) (Review 3) (Failed 0) │
│    │ [Portrait LoRA    ▾] │ [Search captions / names        ]  ⟲ ⟳  [Edit ▾]  ▭──●── │
│    │ System prompt        │ ┌────────┐ ┌────────┐ ┌────────┐ ┌────────┐               │
│    │ ┌──────────────────┐ │ │ thumb  │ │ thumb  │ │ thumb  │ │ thumb  │               │
│    │ │                  │ │ │ name ! │ │ name   │ │ name   │ │ name   │               │
│    │ └──────────────────┘ │ │caption │ │caption │ │caption │ │caption │               │
│ #  │ User message …       │ └────────┘ └────────┘ └────────┘ └────────┘               │
│ ≡  │ Trigger  Prefix  …   │                                                          │
│ ?  │ [●] Skip captioned   │ 2 selected · Caption selected · Compare · Clear · Remove │
│ ☾  │ [Save] [Save as] [⋯] │                                                          │
│ ⚙  │                      │                                                          │
└────┴──────────────────────┴──────────────────────────────────────────────────────────┘
```

- **Rail**: the R mark at 34px; under it the **running ring** while a captioning run, a vast.ai run or a server start
  is going: the share done, named for screen readers ("Captioning, 40 of 120", "vast.ai: downloading the model").
  A click opens the Activity side panel (below). A small dot on the ring while the local servers are loaded and
  holding video memory. At the foot: **Tags and words** (#), **Log** (≡), **Help**, **theme**, **Settings**.
- **PageHeader**: the title "Captions", and under it the counts that the status bar shows today. At the right:
  **Add** (Add images, Add folder, Add folder with subfolders), **Export** (Export dataset, Send folder to RulZ AI
  Trainer), **vast.ai** (Caption on vast.ai, vast.ai runs, Favorite / Ignore this machine), and **Caption all** as the
  primary, a split button with Caption selected and Re-caption flagged. While a run goes it becomes **Stop** (Esc).
- **The command bar over the grid**: the filter as chips with counts (the guide's "list of things" pattern), the
  search, **Undo** and **Redo** buttons, an **Edit** menu (Find and replace, Add text, Remove banned words, Folder
  settings, Compare prompts, Clear list) and the thumbnail size slider.
- **Selection bar**: while images are selected, a line under the command bar: "N selected" and Caption selected,
  Compare prompts, Export selected, Mark as checked, Clear captions, Remove. Right-click keeps its menu.
- **Prompt panel** (left, 380px; 340px under a 1456px window): today's prompt dock as a card. Saved prompts, the
  two prompt boxes, the placeholders hint, then Output (trigger word, prefix, suffix) and **Skip images that already
  have a caption** as a switch. **Save** is secondary; Save as and Delete go in a "⋯" menu; **Preview** stays a button.
  It no longer floats or moves (docks did); it can fold to a 56px strip with its name, to give the grid the width.
- **The grid's cards**: radius 16 on `comfortable-panel`, the selected card with a 2px `accent` edge and the `tint`
  fill, the file name in `ui` text, the review mark as an amber badge with its reason on hover, the caption box with
  16px text on `comfortable-panel-2`, radius 12. The clip mark as a badge. Sizes follow the thumbnail slider as today.
- **Empty state**: with no images, the grid says "Drop images or folders here" with **Add images** as the primary and
  Add folder next to it.
- **Side panels** over the right of the window, up to 480px, Esc closes them:
  - **Activity**: the run's progress, the current file, failures and warnings, Stop; the local servers (loaded on
    which cards, **Start** / **Stop servers**); open vast.ai runs with their state. The progress and messages the status
    bar shows today go here.
  - **Tags and words**: the panel that is a dock today, unchanged inside.
  - **Log**: today's log, in the `sunken` well with the mono font.
  - **Settings**: today's six tabs as sections down one panel (Backend, GPUs, Generation, Video clips, Caption check,
    vast.ai machines) with **Apply**, because a backend change restarts the servers; then *Look* (Light mode, Page
    size, Back to the old UI), applied at once. Ctrl+, opens it.
  - **Help** (new): adding images, captioning locally or on vast.ai, placeholders, the caption check, Preview and the
    keys.
- **Preview** stays its own window (you can keep it beside the main one). It gets a PageHeader: the file name, "12 of
  120", the review badge, and **Previous**, **Next**, **Save and next** as buttons (the keys stay).
- **Dialogs** (Caption on vast.ai, vast.ai runs, Compare prompts, Export dataset, Folder settings, Find and Replace,
  Remove banned words, Re-caption flagged, Preview placeholders): the same words, steps and buttons, at the new sizes.
  **Choose your look** on first start is unchanged in 2.4.0 (it picks dark or light).
- **Keyboard**: every shortcut of today's menus works in both UIs (they are the same actions). The first Tab stop
  skips past the rail; F6 moves between the prompt panel, the command bar and the grid. Window minimum stays 1100 ×
  700.

## Step 4: check it

- Both themes at 1280, 1440 and 1920px wide, both looks, page size 75%, 90% and 110%; switching both ways with images
  listed, a filter and search set, a caption being typed, Preview open, a fake captioning run going and the Tags panel
  open.
- Every command of today's menus reachable in the new UI, by mouse and by keyboard, with the same shortcut.
- The tests pass, with new ones: the switch keeps the state above; the same `QAction`s in both frames; the old
  palette and stylesheet pinned; page size stored only when it is not 90; the side panels open and close with Esc;
  the selection bar shows only with a selection.
- With demo images (generated, no real dataset) and a fake engine: a screenshot of the new main window for the README
  (`docs/screenshots/06-new-look.png`), taken with `tools/screenshots/capture_training_captioner.py`.

## Releases

- **2.4.0**: steps 0 to 4, the new UI behind **Try the new UI**. README section "The new look (preview)",
  `THIRD_PARTY_NOTICES.md` for Lucide (ISC), the `Training-Captioner` wiki pages updated, PR merged and tagged
  `training-captioner-v2.4.0` as `.claude/ship.json` says.
- **2.5.0…**: your feedback from trying it.
- **3.0.0**: after your OK. The new UI is the default, the button reads **Use the old UI**, README and screenshots
  show the new look. **Choose your look** shows the new look's dark and light.
- **3.1.0**: when you say so. Delete `captioner/ui/old_frame.py`, the old palette and stylesheet, the menu bar, toolbar and docks code,
  the switch and its settings key, and the old screenshots.
- **Design guide**, with 2.4.0: add *(new look)* to the app in the PySide6 row, and record what this app adds in Qt:
  moving a menu bar's commands into header buttons, a command bar and a selection bar, and the Activity side panel
  for a one-screen app.

## Proposals (need your OK)

1. **One screen, 72px rail.** Preview stays a separate window; Tags and words, Log, Activity, Settings and Help become
   side panels from the rail.
2. **No menu bar in the new look.** Its commands move to header buttons with menus (Add, Export, vast.ai, Caption
   all), the command bar's Edit menu, and the selection bar. Every shortcut stays.
3. **Caption all is the one primary button**, a split button with Caption selected and Re-caption flagged; it turns
   into **Stop** while a run goes.
4. **The filter becomes chips with counts**, and the status bar's counts move under the page title.
5. **A selection bar** shows the actions for the selected images while any are selected (right-click stays).
6. **The prompt dock becomes a fixed left panel** that can fold, instead of a dock that floats and moves.
7. **An Activity side panel** from the running ring holds the run's progress, the local servers (Start / Stop
   servers) and open vast.ai runs, instead of the status bar and the Server menu.
8. **Settings becomes a side panel** with today's six tabs as sections and **Apply**; the look options apply at once.
9. **A Help side panel** is added; the app has none today.
10. **The old look keeps its own palette** and is not moved to the guide's compact tokens; only the new look uses
    `tokens.json`.
11. **Preview gets visible Previous, Next and Save and next buttons** in its header (the keys stay).
12. **Page size** 75% to 110% (90% at first), stored as `page_size` only when it is not 90.
13. **Versions**: preview 2.4.0, new default 3.0.0, old UI removed 3.1.0.

## What 2.4.0 built

All thirteen proposals, with these differences from the steps above:

- The window's controls (the prompt panel, the grid, the search, the thumbnail slider, the log, Tags and words) are
  made once in `main_window.py`. `ui/old_frame.py` puts them in the old menu bar, toolbar, docks and status bar as
  2.3.0 had them, plus **Try the new UI** at the right end of the toolbar; `ui/new/frame.py` puts them in the rail,
  page header, command bar, prompt card and side panels. A switch takes them out of one frame and into the other.
- The new look styles the standard Qt widgets with one token-based stylesheet (`ui/new/style.py`, object names
  such as `primary`, `ghost`, `danger`, `chip`, `railButton`) instead of a widget library of its own. The old
  look's palette and stylesheet are unchanged; a test pins their SHA-256.
- The old look's menus are the actions' first home, as before; the new look adds the actions to the window
  itself so every shortcut works with no menu bar.
- The new look watches the run, the servers and undo four times a second (they change in many places) to drive
  the ring, Stop and Activity. The hidden status bar's messages go to the header and Activity.
- Settings in the side panel is the dialog's form (`SettingsForm`) with its tabs as sections. In the panel the
  labels sit above their fields, long labels wrap, and a long radio or tick-box text shows its first part with
  the rest as a hint under it (same words). The panel is 560px wide, the others 440px.
- Light or dark in the new look makes the frame again (its icons are drawn in the theme's colours), keeping the
  side panel that was open.
- The prompt panel's fold is saved as `prompt_folded`, written only when folded.
- The log does not open by itself in the new look: the Log button gets a dot instead.
- Preview's header also hides the file name under it (the header shows it).
- Tests: `tests/test_new_look.py` (36): the settings and their defaults, the page-size clamp, the old palette and
  stylesheet hashes, the switch both ways keeping the list, selection, filter, prompt and log, the same actions
  and shortcuts, a home for every menu command, page size, light mode with a panel open, chips, the empty grid,
  the selection bar, Caption all and Stop, side panels and Esc, Settings and Back to the old UI, the log dot,
  status messages, the prompt fold, Activity with no vast.ai call, the Preview header and the cards.
- **Undo** and **Redo** are in the page header, not in the command bar.
- The ring says "Captioning, N of M" or "Working"; the instance's own steps (such as the model download) show as the
  latest message in Activity.
- No minimum window size is set; the window opens at 1400 x 900.
