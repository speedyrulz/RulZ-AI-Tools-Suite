# RulZ Image Grid: plan for the new look

Written 2026-12-19 against the RulZ Design Guide (GitHub copy `speedyrulz/RulZ-Design-Guide`, the page-size rule of
that day). The app then: version **1.4.0**, WPF on .NET Framework 4.8, compact look, one window. The preview ships in
**1.5.0**.

## How the rollout works (the same for every app)

| Stage | Version | What the user sees |
| --- | --- | --- |
| Preview | 1.5.0, then 1.6.0… as it changes | The old UI is the default. **Try the new UI** at the right end of the status bar opens the new one (the toolbar is full at the window's default width); its settings panel has **Back to the old UI**. |
| New UI is the default | **2.0.0** (after you OK it) | The new UI opens by default. The button goes the other way: **Use the old UI**. |
| Old UI removed | 2.1.0 (when you say so) | The old UI, its button, its settings key and every file only it uses are deleted. |

- The choice is kept in `settings.ini` as `ui=new|old`. At 2.0.0 the app reads a new key instead, so everyone
  lands on the new UI once; after that their choice sticks again.
- Switching is live: no restart. The images, their order, the labels, every layout setting, the selection and the
  zoom stay as they are.
- Both UIs drive the same grid code, so adding, moving, labelling and exporting behave the same in both, and the
  saved image is the same pixel for pixel. Nothing about the export changes in this redesign.

## Step 0: make the UI swappable (no visible change)

`MainWindow.cs` built the toolbar, the settings panel and the status bar in its constructor, mixed with the grid
logic. Split it so the two UIs are files you can delete one of later:

- `src/MainWindow.cs` keeps the window, the grid canvas and its scroller, zoom, the sharper tiles, drag and drop,
  loading, the keys and the export. It creates the setting controls (from the current settings, so a switch keeps
  them) and talks to the UI through the abstract class `UiLayout` (`src/UiLayout.cs`): build the window's content,
  the empty-grid hint, the grid's numbers, the theme and the selection.
- `src/OldUi/OldLayout.cs`: the old toolbar, settings panel and status bar, moved without changes, plus **Try the
  new UI**.
- `src/NewUi/…`: the new look (below).
- `Theme.cs` loads one of two style sheets: `src/Theme.xaml` (old) or `src/NewUi/NewTheme.xaml` (new). WPF restyles
  every control on the switch, so the export dialog and the small dialogs follow the look without a copy of each.
- The existing tests must still pass, and the old UI must look and act exactly as 1.4.0.

## Step 1: tokens (`src/NewUi/NewPalettes.cs`)

The guide's **comfortable** colours in both themes, from `tokens.json`. They fill the same brush keys the old look
uses (`Back` = comfortable-bg, `Panel`, `Control` = panel-2, `Dim` = muted…), plus the new ones: `Rail`, `Body`,
`Faint`, `AccentSoft`, `AccentDisabledBg/Fg`, `DangerBg/Text/Border`, `Ok`. The grid's workspace is
`comfortable-rail` in dark and `comfortable-hover` in light. Type in pixels (WPF): 14 / 15 / 16 / 18 / 22 / 24 / 28,
Segoe UI Variable Text and Display, nothing under 14px.

## Step 2: the controls (`src/NewUi/NewTheme.xaml`, `src/NewUi/Icons.cs`, `src/Ui.cs`)

- **Buttons** 40 / 48 / 58px, radius 10 / 12; primary, secondary, ghost and danger; dark-theme primary hover darkens
  (86% accent over the page); a disabled primary uses the accent-disabled colours, not a fade.
- **Inputs** 48px on `comfortable-panel`, radius 12, `border-strong` edge; the number boxes become steppers
  (− value +). **Drop-down lists** the same, with a 12px-radius menu.
- **Checkboxes** 22px radius 6, tick stroke 3. **Sliders** with a 20px thumb.
- **Focus**: a 2px accent ring offset 2px on every control (white on red fills); none at startup.
- **Icons**: Lucide 0.544.0 path data drawn by WPF's own path parser, stroke 2, at 20px in buttons and 24px in the
  rail. Lucide's ISC notice goes in the README's licence section.

## Step 3: the frame and layout

The guide calls an app with one screen **one screen**: it gets the **72px icon rail** at every width, as Image
Tournament does.

```
┌────┬────────────────────────────────────────────────────────┬──────────────────┐
│ R  │ 12 images in a 4 × 3 grid   [+ Add images] [A-Z] [−] [Clear all] [Export image] │
│    │ Tiles 1,200 × 1,200 px · saved image 5,269 × 4,174 px    │ Layout          │
│ ◔  ├────────────────────────────────────────────────────────┤ Grid             │
│    │                                                        │  Columns  [− 4 +] │
│    │                  the grid (workspace)                  │  Padding  [− 36 +]│
│    │                                                        │  Background  ▾   │
│ ?  ├────────────────────────────────────────────────────────┤ File names       │
│ ☾  │ Added 12 images.        Zoom ───●──── 19.9%  Fit  100% │ Row & column labels │
│ ⚙  │                                                        │ [Auto-size text…] │
└────┴────────────────────────────────────────────────────────┴──────────────────┘
```

- **Rail**: the R mark at 34px; under it a turning ring while images load (the "what is running" slot, named in
  words for screen readers); the foot: **Help**, **theme** (sun / moon), **Settings**.
- **PageHeader**: the grid as the title ("12 images in a 4 × 3 grid"), one line naming the tile size and the saved
  image's size at 100% (the numbers the old *Output* section showed). At the right: **Add images**, **Sort A–Z**,
  **Remove**, **Clear all**, and **Export image** as the one primary button. Under a narrow window the buttons drop
  their words (icon only, tooltip and screen-reader name kept).
- **Grid** fills the middle, with a bar under it: the status line on the left, the zoom slider, the zoom in words,
  **Fit** and **100%** on the right.
- **Layout panel** at the right (380px, 340px under a 1456px window), always open because it is the work: *Grid*
  (columns, padding, background, text colour, enlarge), *File names*, *Row & column labels* (the two label boxes)
  and **Auto-size text & padding**. Every option prints its hint under it.
- **Settings** (side panel from the gear, over the right of the window): **Light mode**, **Page size** (a slider from
  75% to 110% in 5% steps, 90% until you choose another, as the guide asks), **Back to the old UI**.
- **Help** (side panel): the mouse and the keys.
- **Empty state**: "Drop images here", a line saying a folder works too and they are added in name order, and one
  **Add images** button; **Export image** is greyed until there are images.
- **Dialogs**: the message boxes (clear all, images that could not be opened, nothing to export) become one themed
  dialog with the same words and the same defaults; Esc cancels. The label editor and the export dialog take the new
  styles and sizes. **Choose your look** (first run) stays in the old look during the preview and is redrawn at 2.0.0.
- Window minimum stays 800 × 500.

## Step 4: check it

- Both themes, at 1280, 1440 and 1920px wide, both looks, switching both ways with images loaded.
- Keyboard: every control reachable with Tab; Ctrl+O, Ctrl+E, Delete, Esc and Ctrl+wheel work the same in both UIs.
- `build.ps1 -Test` passes, with a test that the switch keeps the images and every setting.
- A screenshot of the new look in `docs/screenshots`.

## Releases

- **1.5.0**: steps 0 to 4, the new UI behind **Try the new UI**. README section "The new look (preview)", wiki page
  updated, PR merged and tagged `image-grid-v1.5.0` as `.claude/ship.json` says.
- **1.6.0…**: your feedback from trying it.
- **2.0.0**: after your OK. The new UI is the default, the button reads **Use the old UI**, README and screenshots
  show the new look, the design guide's "Which look to use" table lists Image Grid in the new look.
- **2.1.0**: when you say so. Delete `src/OldUi/`, `src/Theme.xaml`, the old `Palette` values, the old drawing of
  **Choose your look**, the switch and its settings key, and the old screenshots.

## Decisions taken (the same as Image Tournament's, unless you say otherwise)

1. **Where the options live.** The layout options are the work, so they stay in view, in a panel at the right of the
   grid rather than behind the gear. Only the app's own settings (light mode, page size, the old UI) go in the
   settings panel.
2. **The output numbers** move from the panel's *Output* section into the PageHeader.
3. **Themed dialogs** in place of the Windows message boxes, in the first preview.
4. **Page size**: 75% to 110%, 90% by default, kept as `pageSize` in `settings.ini` only when it is not 90%.
5. **The export dialog** keeps its layout and takes the new controls and type sizes; it is not redrawn as a page.
