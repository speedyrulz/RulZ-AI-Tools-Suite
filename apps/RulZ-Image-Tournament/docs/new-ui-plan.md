# RulZ Image Tournament: plan for the new look

Written 2026-12-19 against the RulZ Design Guide copied that day (live version `1797713417-811c`).
The app then: version **1.5.0**, WinForms on .NET Framework 4.8, compact look, one window. The preview shipped in
**1.6.0**; the notes marked *As built* say where it differs from the first draft.

## How the rollout works (the same for every app)

| Stage | Version | What the user sees |
| --- | --- | --- |
| Preview | 1.6.0, then 1.7.0, 1.8.0… as it changes | The old UI is the default. A **Try the new UI** button opens the new one; the new one has **Back to the old UI**. |
| New UI is the default | **2.0.0** (after you OK it) | The new UI opens by default. The button now goes the other way: **Use the old UI**. |
| Old UI removed | 2.1.0 (when you say so) | The old UI, its button, its settings key and every file only it uses are deleted. |

- The choice is remembered in `settings.ini`. During the preview the key is `ui=new|old`. At 2.0.0 the app reads a
  new key (`uiDefault2=old`) instead, so everyone lands on the new UI once, even if they went back to the old one
  during the preview; after that their choice sticks again.
- Switching is live: no restart, the tournament, zoom and options stay as they are.
- Both UIs drive the same tournament code, so a pick, undo, file move or saved state behaves identically in both.
  Nothing about what happens to your files changes in this redesign.

## Step 0: make the UI swappable (no visible change)

`MainForm.cs` mixed the tournament logic with the toolbar it builds. Split it so the two UIs are two
files you can delete one of later:

- `src/MainForm.cs` keeps the window, the `CompareView`, the tournament, picking, undo, file handling, saving, drag
  and drop, single instance and the keys. It talks to the UI through the abstract class `UiLayout` (`src/UiLayout.cs`):
  build and tear down, show the options and the status, ask a question, and the welcome and champion texts. The
  options themselves live in `MainForm`, so both UIs read and write the same values.
- `src/OldUi/OldLayout.cs`: the old `BuildUi`, `ApplyTheme`, `MakeButton…`, moved without changes, plus the
  **Try the new UI** button.
- `src/NewUi/…`: the new look (below).
- The existing `TournamentTests.cs` must still pass, and the old UI must look and act exactly as 1.5.0.

This step ships inside 1.6.0, not on its own.

## Step 1: tokens (`src/NewUi/NewPalettes.cs`)

A second palette with the guide's **comfortable** values, both themes, taken from `tokens.json`:
`comfortable-rail`, `-bg`, `-panel`, `-panel-2`, `-hover`, `-border`, `-border-strong`, `-text`, `-body`, `-muted`,
`-faint`, plus `accent`, `accent-hover`, `accent-text`, `accent-soft`, `accent-disabled-bg/fg`, `ok`, `warn`,
`danger-bg/-text/-border`, `track`. The old `Palette` stays untouched for the old UI.

Type in points (WinForms): 14px = 10.5pt, 15px = 11.25pt, 16px = 12pt, 18px = 13.5pt, 22px = 16.5pt, 28px = 21pt,
34px = 25.5pt. Segoe UI Variable Text for text, Segoe UI Variable Display for titles and numbers, Cascadia Code
for paths, each falling back to Segoe UI / Consolas where missing. Nothing under 14px.

- *As built*: paths use the normal text font; no monospace font is used.

## Step 2: the controls (`src/NewUi/NewControls.cs`)

Owner-drawn, built on the existing `RoundPaint` helpers:

- **Buttons** 40 / 48 / 58px, radius 10 / 12; variants primary, secondary, outline, ghost, danger. Dark-theme
  primary hover darkens (86% accent over the page). Disabled primary uses the accent-disabled colours, not a fade.
- **SegmentedControl** for *Side by side* / *Split* (selected = inverted: text fill, bg text).
- **Checkbox** 22px radius 6 and **Switch**.
- **Icon button** 40 / 44px with a tooltip and an accessible name.
- **Focus**: 2px accent ring offset 2px (white on red fills); the image area shows focus with a 1px border-strong.
  No ring at startup.
- The guide allows WinForms to keep the **native combo box and text box**: they get the 48px height, panel fill
  and border-strong edge by sitting in a drawn frame.
- **Icons**: Lucide, drawn from their SVG path data by a small path renderer, so they are sharp at every DPI and
  need nothing at build time. About 15 icons: ImagePlus, FolderPlus, Columns2, SplitSquareHorizontal (split),
  Maximize (fit), Undo2, RotateCcw/Plus (new tournament), Sun, Moon, Settings, CircleHelp, Trophy, FolderOpen,
  ChevronLeft, ChevronRight, X. Lucide's ISC notice goes in the README's licence section.
- *As built*: `src/NewUi/Icons.cs` (Lucide 0.544.0 path data and an SVG path parser), `NewControls.cs` (button,
  segmented control, checkbox, progress ring, choice card, text, text field, stack, and a slider since 1.7.0) and `NewDialog.cs`. There is
  no switch: every option is a checkbox, as before.

## Step 3: the frame and layout

The guide calls this app **one screen**, so it gets the **72px icon rail** at every width:

```
┌────┬──────────────────────────────────────────────────────────────┐
│ R  │ Round 2 · Match 3 of 8                [Side by side|Split] ⤢ ↶ │  PageHeader
│    │ 41 images left · 12 of 63 matches decided · Losers: moved to   │
│ ◔  │ "Losers" beside each image                                     │
│    ├──────────────────────────────────────────────────────────────┤
│    │                                                              │
│    │            left image          │          right image        │  CompareView
│    │                                                              │
│ +  ├──────────────────────────────────────────────────────────────┤
│ ?  │   [ ◀  Keep left ]          name · 4000×3000         [ Keep right  ▶ ]   │
│ ☾  │                                                              │
│ ⚙  │                                                              │
└────┴──────────────────────────────────────────────────────────────┘
```

- **Rail** (top to bottom): the R mark at 34px; the tournament's **ProgressRing** (matches decided of total,
  the "what is running" slot, with its state in words for screen readers); then the foot: **Add images** (a menu:
  *Add images…*, *Add folder…*), **Help** (opens the controls table as a side panel up to 480px), **theme**
  (Sun/Moon), **settings**.
- **PageHeader**: the round and match as the title (card-title size, so the images keep the room); one line under
  it naming every number, and saying plainly what happens to the loser. At the right: the view switch, **Fit**,
  **Keep zoom**, **Undo**.
- **Images** fill the rest, edge to edge: a work screen uses the full width.
- **Pick bar** at the bottom: **Keep left** and **Keep right** as 58px buttons, the file names between them.
- **Settings panel** (side panel from the gear): *Loser* (the four choices as ChoiceCards, Delete permanently in
  the danger style with its warning printed), the Losers folder field with *Browse*, *Subfolders*, *Shuffle*,
  *Light mode*, a **page size** (90 / 100 / 115%; from 1.7.0 a 75% to 110% slider, 90% by default, as the guide now
  asks), **New tournament** (danger), and **Back to the old UI**.
  Every option prints its hint under it instead of only in a tooltip.
- **Empty state**: a short welcome with one primary **Add images** button and the drop hint.
- **Champion state**: the champion large, title "Champion: name", line "Decided in 63 matches", buttons
  **Show in Explorer** (primary) and **New tournament**.
- **Dialogs**: the ten `MessageBox` questions (resume, missing images, delete permanently, errors…) become one
  themed dialog in the guide's Dialog style, same words, same defaults, Esc cancels. The first-run **Choose your
  look** dialog is redrawn in the new look.
  *As built* (1.8.7): Esc and the X answer nothing, so on the resume question they keep the saved tournament.
- Window minimum stays 900 × 560. Under 1240px nothing changes (the rail is already 72px); the PageHeader's
  buttons drop their words before anything is cut.
- *As built*: **Add images** and **Add folder** are in the PageHeader, not the rail (the guide keeps page actions
  out of the rail); **Keep zoom** is in the settings panel; the pick bar shows the key hint between the buttons
  (the file names are already on the images). **Choose your look** stays in the old look during the preview and
  is redrawn at 2.0.0.

## Step 4: check it

- Both themes, at 1280, 1440 and 1920px wide and at 100%, 150% and 200% Windows scaling (the guide's phone width
  does not apply to a desktop window; the minimum size is checked instead).
- Contrast: text 4.5:1, outlines and focus 3:1 (the guide's values already pass; checked again on the drawn
  controls).
- Keyboard: every control reachable with Tab, all the existing keys (← → A D 1 2, Ctrl+Z, + − F 0 Home, V S,
  Ctrl+O, Ctrl+Shift+O) work the same in both UIs, held keys and double-clicks still don't make picks.
- `build.ps1 -Test` passes; a test that each UI sets the same options and both read the same `settings.ini`.
- New screenshots: `docs/screenshots` (both looks) and the launcher catalog's `catalog/image-tournament/screenshots`
  at 2.0.0.

## Releases

- **1.6.0**: steps 0 to 4, the new UI behind **Try the new UI** (at the right end of the old toolbar, next to
  *Light mode*). README section "The new look (preview)", wiki page updated, PR merged and tagged
  `image-tournament-v1.6.0` as `.claude/ship.json` says.
- **1.7.0…**: your feedback from trying it.
- **2.0.0**: after your OK. The new UI is the default, the button reads **Use the old UI**, README and screenshots
  show the new look, the design guide's "Which look to use" table says Image Tournament is in the new look.
- **2.1.0**: when you say so. Delete `src/OldUi/`, the old `Palette`, `ChooseLook.cs`'s old drawing, the switch
  and its settings key, the old screenshots, and the README's mention of the old UI.

## Decisions (taken: the proposals)

The guide says the **WinForms rail** and the **one-screen 72px rail** are "not designed yet: ask the owner".
This plan proposes them above. These were the open choices in it; the owner chose every proposal:

1. **The two Keep buttons.** The guide allows one primary (red) button per view, but the two picks are equal.
   Proposed: both as large **outline** buttons (red border and text) that fill red on hover and while their key is
   held. Alternative: both solid red, as today, as a stated exception.
2. **Where the options live.** Proposed: loser action, folder, subfolders and shuffle move into the settings
   panel, with the loser action always printed under the title. Alternative: keep them in a second header row.
3. **Themed dialogs** in place of the Windows message boxes: in 1.6.0 (proposed) or later.
4. **Page size** setting (90 / 100 / 115%): in (proposed) or out.
5. **Updating the live design guide** artifact afterwards with the WinForms rail as built, so the next apps
   (Image Grid, the Qt apps) follow it.

## For the live design guide: the WinForms one-screen rail, as built (1.6.0)

The guide marks the WinForms rail and the one-screen 72px rail "not designed yet". This is what Image Tournament
built, ready to paste into the guide's Navigation section:

- **Rail**: 72px at every width, `comfortable-rail` fill, 1px `border` at its right edge. Top: the mark, 34px tall,
  20px from the top. Under it, 24px down: the app's **ProgressRing** at 56px (its "what is running" slot), hidden
  when nothing is running, named in words for screen readers ("12 of 63 matches decided").
- **Rail foot**: icon-only ghost buttons, 44px, 4px apart, 16px from the bottom, in this order from the top: Help
  (circle-help), theme (sun in dark, moon in light), Settings (settings). Each has a tooltip and an accessible name.
- **No page actions in the rail.** Add, view switches and undo go in the PageHeader at the right of the title. When
  the title would get less than 320px, those buttons drop their words (icon only, tooltip kept).
- **PageHeader**: card-title (24px) title, one 16px muted line of numbers, one 15px line saying what the main
  action does to files (danger-text when it deletes). Side padding 32px, 24px under a 1456px window.
- **Side panels** (Settings, Help): over the right of the window, up to 460px, panel fill, a 24px title with a
  ghost close button, a scrolling body. Esc closes and gives focus back to the rail button that opened it.
- **Equal pair of main actions** (Keep left / Keep right): two 58px outline buttons that fill on hover and while
  their key is pressed, an exception to "one primary per view" because neither choice is preferred.
- **Page size** setting: a slider from 75% to 110% in 5% steps, 90% until the user chooses another (the guide's
  rule since 2026-12-19), applied on top of Windows scaling. Image Tournament follows it from 1.7.0.
- **Which look to use**: RulZ Image Tournament: comfortable, one screen, 72px rail (preview from 1.6.0).
