# RulZ Pose and Body Match: plan for the new look

**Status:** the new look shipped as a preview in 0.2.0. 1.0.0 (new look by default) and 1.1.0 (old look removed) are
still to come. Differences from this plan: a click on the rail's ring does nothing (scrolling to the library was not
built), the *Look* group in Settings is called **Appearance**, and the header button is called **Unload**. The rest of
this page is the plan as it was written.

Written 2026-12-19 against the RulZ Design Guide (GitHub copy `speedyrulz/RulZ-Design-Guide`, main of that day). The
app then: version **0.1.4**, Python 3.12 + PySide6, the guide's compact look (48px top bar, 14px text, 32/36/44px
controls), installed from source by the launcher. The preview ships in **0.2.0**.

This is the third app after Image Tournament (WinForms) and Image Grid (WPF), and the **first PySide6 app**: the guide
lists the rail in PySide6 as "not built yet", so this app builds it first, and the guide is updated after it.

## What the app has today (nothing below is dropped)

| Where | What |
| --- | --- |
| Top bar | R mark and "Pose and Body Match"; a note saying what a hand-over did (copied, saved…); the engine badge ("NLF · RTX 4060 Ti · loaded"); **Unload now**; theme; **Settings** |
| Input panel | Drop zone, **Browse**, **Paste** (also Ctrl+V); the people found drawn on the image, click one to match it; "1 person found" |
| Library panel | Library list, **New**; "10 of 10 analysed for NLF"; the sources list, **Add**, **Remove source**, **Remove library**; **Analyse** / **Stop** with progress and the current file; the last run's summary |
| Controls panel | **Pose** and **Facing** weights, **Match mirrored poses**, **Minimum score**, **Show top** |
| Results panel | "9 shown of 9 scored · 10 in the library"; chips **Matches 9**, **No person found 1**, …; the grid of tiles (thumbnail, file name, score, Mirrored badge, Pose and Facing, limbs); double-click or Enter opens Compare; drag out to ComfyUI; right-click: Copy image, Copy path, Open folder, Save copy to a folder, and for a mirrored match the flipped versions |
| Compare window | Input, Reference and Score cards: the skeletons, the total, Pose and Facing, **Show flipped**, each body's facing in words, the per-limb table with "agrees" badges; click another person in the reference to score them; drag or right-click the reference |
| Dialogs | New library / Add to the library; Settings (engine, graphics card, idle minutes, theme, **Clear saved results…**); not enough video memory (a button per other card); confirm; message |

## How the rollout works (the same for every app)

| Stage | Version | What the user sees |
| --- | --- | --- |
| Preview | **0.2.0**, then 0.3.0… as it changes | The old UI is the default. **Try the new UI** in the top bar, left of the engine badge, opens the new one; its Settings panel has **Back to the old UI**. |
| New UI is the default | **1.0.0** (after you OK it) | The new UI opens by default. The button goes the other way: **Use the old UI**. |
| Old UI removed | 1.1.0 (when you say so) | The old UI, its button, its settings key and every file only it uses are deleted. |

- 1.0.0 is "one up" from 0.x. It also makes this the app's first 1.0.
- The choice is kept in `settings.json` as `"ui": "new" | "old"`. At 1.0.0 the app reads a new key instead, so
  everyone lands on the new UI once, and after that their choice sticks again.
- Switching is live: no restart. The library, the input and the person picked, the results, the weights and filters,
  an analysis that is running and the loaded engine all stay as they are. An open Compare window is redrawn in the new
  look with the same match.
- Both UIs drive the same search flow, engine host and hand-over code, so the scores, the order and what is handed to
  ComfyUI are the same in both. Nothing about matching changes in this redesign.

## Step 0: make the UI swappable (no visible change)

`main_window.py` holds both the search flow (tokens, engine host replies, hand-over) and the building of the top bar
and the four panels. Split them so one UI can be deleted later:

- `main_window.py` keeps the flow. It talks to the panels through the signals and methods they already have
  (`input_chosen`, `person_clicked`, `library_selected`, `analyse_requested`, `changed`, `result_activated`…) and asks
  a layout object (`ui/layout.py`, `UiLayout`) for the frame: build it, show the engine state, show a note, show what
  is running, tear down.
- `ui/old/`: the top bar and today's arrangement of the panels, moved without changes, plus **Try the new UI**.
- `ui/new/`: the rail, the page header, the panels' new arrangement, the Settings and Help side panels.
- The panels (`input_panel.py`, `library_panel.py`, `controls.py`, `results.py`) and `compare.py` stay shared where
  only their sizes change. They already take every size, radius and colour from `theme`, so the new values reach them
  without a copy. A panel whose arrangement changes in the new look gets a new-look version in `ui/new/` with the same
  signals.
- All the UI tests (`tests/ui/`, pytest-qt, offscreen) must still pass, and the old UI must look and act exactly as
  0.1.4.

## Step 1: tokens (`theme.py`, `design/tokens.json`)

- Replace `design/tokens.json` with the guide's current copy. It only **adds** tokens (`comfortable-*`, `rail-*`,
  `tint-*`, `chart-*`, `accent-disabled-*`, `ok-bg/-text`). Every token the app uses today keeps its value (checked),
  so the old look does not move.
- `theme.py` gets the guide's density switch: in the new look the plain names point at the comfortable values
  (`bg` → `comfortable-bg`, `control-md` → `comfortable-control-md` = 48px, body text 16px…). Code keeps asking for the
  plain names, as the guide says for toolkits without CSS variables, so the widgets restyle themselves.
- Type in points at 0.75: 14px = 10.5pt, 16px = 12pt, 22px = 16.5pt; nothing under 14px in the new look.
- **Page size**: the new look scales every token by the page size (75% to 110% in 5% steps, 90% until you choose
  another), rebuilds the stylesheet and lays the window out again. Qt has no equivalent of WPF's layout scale, so the
  new UI is rebuilt at the new size, as a look switch does; the state lives in the flow, not in the widgets. The focus
  ring stays two screen pixels at every size. Thumbnails and skeletons are drawn at the screen's real pixels, so they
  stay sharp. Kept as `page_size` in `settings.json` only when it is not 90.

## Step 2: the controls (`widgets.py`)

`widgets.py` already paints the guide's controls (Button, IconButton, Badge, Chip, Switch, Checkbox, ProgressBar) and
shows focus only after Tab, as the guide asks for Qt. In the new look:

- **Buttons** 40 / 48 / 58px, radius 10 / 12; primary, secondary, ghost, danger. In dark the primary's hover darkens
  (86% accent over the page). A disabled primary uses the accent-disabled colours, not a fade.
- **Inputs** 48px on `comfortable-panel`, radius 12, `border-strong` edge; **Minimum score**, **Show top** and the idle
  minutes become steppers (− value +). **Drop-down lists** (library, engine, card) the same, with a 12px-radius menu.
- **Sliders** with a 6px track and a 20px thumb. **Switches** and **checkboxes** at the new sizes (checkbox 22px,
  radius 6, tick stroke 3).
- **Chips** 40px, **badges** 16px icons. **Progress**: the bar with a percentage stays 16–18px tall (the guide's Qt
  exception).
- **Icons**: the Lucide 0.544.0 paths `theme.py` already has, at 20px in buttons and 24px in the rail, plus the few new
  ones the rail and panels need (circle-help, x, arrow-left, …).

## Step 3: the frame and layout

The app is **one screen**: matching (input, library, controls, results) is one job, and Compare is a closer look at
one result. So, as in Image Tournament and Image Grid, it gets the **72px icon rail** at every width and no list of
places.

```
┌────┬──────────────────────────────────────────────────────────────────────────────┐
│ R  │ Best matches for beach-03.jpg                  [NLF · RTX 4060 Ti · loaded] [⏻] │
│    │ 9 shown of 9 scored · 10 in the library "Poses"                                │
│ ◔  ├──────────────────────┬───────────────────────────────────────────────────────┤
│    │ Input                │ Pose   ───────●──────── 50   Facing ───────●─────── 50 │
│    │ ┌──────────────────┐ │ [●] Match mirrored poses   Minimum [− 0 +]  Top [− 200 +] │
│    │ │  image, people   │ │ (Matches 9) (No person found 1)                         │
│    │ └──────────────────┘ │ ┌──────┐ ┌──────┐ ┌──────┐ ┌──────┐                    │
│    │ [Browse] [Paste]     │ │ tile │ │ tile │ │ tile │ │ tile │                    │
│    │ Library              │ │  96  │ │  96  │ │  88  │ │  88  │                    │
│ ?  │ [Poses       ▾] [New]│ └──────┘ └──────┘ └──────┘ └──────┘                    │
│ ☾  │ 10 of 10 analysed    │                                                        │
│ ⚙  │ [▶ Analyse]          │                                                        │
└────┴──────────────────────┴───────────────────────────────────────────────────────┘
```

- **Rail**: the R mark at 34px; under it the "what is running" slot. While a library is analysed it is a ring with the
  share done, named in words for screen readers ("Analysing Poses, 412 of 1,000"); a click scrolls to the library. At
  the foot: **Help**, **theme** (sun / moon), **Settings**. No search: the app has no settings or places to search.
- **PageHeader**: the title says where you are: "Match a pose" before there is an input, then "Best matches for
  *file name*". The line under it gives the counts ("9 shown of 9 scored · 10 in the library *Poses*"). At the right:
  the **engine badge** and **Unload now**, which today sit in the top bar. The note saying what a hand-over did
  becomes a toast at the bottom right.
- **Left column** (380px, 340px under a 1456px window), one card each:
  - **Input**: the drop zone with the image and the people found, **Browse** and **Paste**, the line under it.
  - **Library**: the list and **New**, the analysed count, the sources (folded to a one-line summary when the window
    is short), **Add**, **Remove source**, and **Remove library** in a "More" menu (it is rare and destructive).
    **Analyse** is the view's one primary button, with **Stop**, the progress bar and the current file while it runs.
- **Results** fill the rest. The controls become a bar over the grid: the two weight sliders on one row, the mirror
  switch and the two steppers on the next. Then the filter chips with counts (the guide's "list of things" pattern),
  then the tiles: radius 16, the score at 28px, the Mirrored badge, Pose and Facing on one line. Drag out and the
  right-click menu stay exactly as they are.
- **Empty states**: no library: a card "Make a library first" with **New library** as the primary. No input: the drop
  zone says "Drop an image here, or paste one" with **Browse**. A library not analysed for this engine: the results
  say so and point at **Analyse**.
- **Compare** stays its own window (you can keep it beside the main one and drag from it). It gets a PageHeader of its
  own: the reference's file name as the title, the score and the Mirrored badge, and at the right **Show flipped** and
  the hand-over actions as buttons (**Copy image**, **Open folder**, **Save copy**), which today are only on
  right-click. Then the Input, Reference and Score cards as today, at the new sizes; the per-limb table uses the `ok`
  tint for "agrees".
- **Settings** (side panel from the gear, over the right of the window, up to 480px): *Engine* (engine, graphics card,
  idle minutes, with **Apply**, because a changed engine or card restarts the engine), *Look* (**Light mode**, **Page size**,
  **Back to the old UI**, applied at once), *Saved results* (**Clear saved results…**, danger, greyed with its reason
  while an analysis runs).
- **Help** (side panel, new): how to match (library, Analyse, input), what Pose, Facing and mirrored mean, getting a
  match into ComfyUI, and the keys (Ctrl+V, Enter, Esc, Tab).
- **Dialogs** (New library, not enough video memory, confirm, message): the same words and buttons, at the new sizes,
  radius 16, title 22px. They already are the app's own dialogs, so nothing changes from Windows boxes.
- **Keyboard**: the first Tab stop skips past the rail; Esc closes a side panel and gives the focus back. Window
  minimum stays 1100 × 700; the narrow layout (left column 340px, header buttons icon-only) starts under 1456px.

## Step 4: check it

- Both themes at 1280, 1440 and 1920px wide, both looks, page size 75%, 90% and 110%; switching both ways with a
  library loaded, an input picked, results shown, Compare open and an analysis running.
- Every control reachable with Tab; Ctrl+V, Enter, Esc and drag out work the same in both UIs.
- `build.ps1 -Test` passes, with new tests: the switch keeps the library, input, person, weights, filters, results and
  a running analysis; page size is stored only when it is not 90; the stepper and side panel behave.
- With the test engine (`FAKE`) and drawn stick figures, as the README's screenshots already are: a screenshot of the
  new main window and of Compare in `docs/images`.

## Releases

- **0.2.0**: steps 0 to 4, the new UI behind **Try the new UI**. README section "The new look (preview)", the
  `Pose-Match` wiki page updated, PR merged and tagged `pose-match-v0.2.0` as `.claude/ship.json` says.
- **0.3.0…**: your feedback from trying it.
- **1.0.0**: after your OK. The new UI is the default, the button reads **Use the old UI**, README and screenshots
  show the new look.
- **1.1.0**: when you say so. Delete `ui/old/`, the compact half of the density switch, the old top bar, the switch
  and its settings key, and the old screenshots.
- **Design guide**, with 0.2.0: add the app to the PySide6 row of "One look in every app", and record how the rail and
  page size were built in Qt, as was done for WinForms and WPF.

## Proposals (1 to 8 built in 0.2.0)

1. **One screen, 72px rail.** Compare stays a separate window rather than becoming a second place on the rail.
2. **The engine badge and Unload now** move from the top bar into the PageHeader's right side. The rail's running slot
   is for the analysis ring only.
3. **Analyse is the one primary button.** **Remove library** moves into a "More" menu on the Library card.
4. **The controls become a bar over the results** instead of their own card, so the grid gets more height.
5. **Compare's hand-over actions get visible buttons** in its header (right-click and drag stay).
6. **A Help side panel** is added; the app has none today.
7. **Settings becomes a side panel**: engine changes keep an **Apply** button, the look options apply at once.
8. **Page size** works by rebuilding the new UI at the new size (live, no restart), stored as `page_size` only when it
   is not 90.
9. **Versions**: preview 0.2.0, new default 1.0.0, old UI removed 1.1.0.
