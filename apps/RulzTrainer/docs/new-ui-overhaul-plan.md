# New UI overhaul plan: the "Rail" look

Status: chosen by the owner on 2026-12-18. Phases 0 (4.129.2), 1 (4.130.0), 2 (4.131.0), 3 (4.132.0) and
4 (4.133.0), 5 (4.134.0, 4.135.0, 4.136.0), 6 (4.143.0, 4.144.0, 4.145.0) and 7 (5.0.0) are done. This file is the
plan and the record of how each phase was built.

The owner's verdict on the new UI as of 4.129: hard to read, hard to find things, everything too small, too much
text, and confusing for someone new. It is not ready to become the default (5.0.0). Three looks were mocked up on a
design canvas and the owner picked **option B, "Rail"**:

- Canvas: <https://claude.ai/artifact/V6Ehp2kfLHguZnh1jvaPZX> (row B: B1 Train Guided, B2 Train All settings,
  B3 Run page; the top row is 4.129 for comparison).

This plan turns that look into shippable steps. The framework stays as it is: the five places, the run pill, Guided
and All settings, the eight sections and their sub-groups, the summary with Start, the run views, the API, the
draft and the schema. No route, no API answer and no setting changes unless a phase below says so.

## What changes, in one table

| | 4.129 | Rail |
|---|---|---|
| Places | Top bar, 48 px, text tabs | Left rail, 256 px, icon and name per place, 52 px rows |
| Running job | Pill in the top bar | Card in the rail: ring with the percentage, job name, time left; "2 queued" badge on Runs |
| GPUs and memory | Strip under the top bar | Meters in the rail, under the running job |
| Search, help, theme, settings | Top bar | Foot of the rail |
| Body text | 14 px | 16 px |
| Hints | 12 px, faint on near-black | 15 px, muted |
| Page title | 14 to 15 px | 34 px display |
| Section and card titles | 15 px | 24 to 28 px display |
| Buttons and boxes | 32 to 36 px | 48 px (Start 58 px) |
| Surfaces | Page #050505, cards #0c0c0e (one step apart) | Page #111114, rail #0a0a0c, cards #1a1a1e, raised #242429 |
| Sections | Numbered text list | A tile each: icon on a tinted square, name, count of settings |
| Guided | Stacked text cards | The eight steps drawn as a path with their current values, picture-led choices |
| A setting | Label, hint, small control in a row | A tile: label, large control, hint; drawn controls where a picture says more |
| Summary | Text table | "Your run" ticket: a ticked row per part, three estimate tiles, one status line, Start |
| Run overview | Row of small stat tiles, charts, pictures at the side | Progress ring and four key numbers, then pictures, then charts |

## Decisions already made by picking B

1. **Sections get a colour.** The design guide says red has one job and nothing else is coloured. Rail gives each
   section an icon on a tinted square (the six chart colours, plus neutral for Experiment and Where to run). The
   rule becomes: red still means "act" and "state"; section tints are for finding your place, used only on the icon
   square, never on text, buttons or borders that mean something. The guide is changed to say so (phase 0).
2. **The scale changes for this app.** Larger type and controls go into the guide as a second density ("comfortable")
   so the launcher and the other apps keep theirs.
3. **Windows look, sentence case, Lucide icons, no emoji, one red button per view** all stay.

## Open questions (each has a default; answer only the ones you want changed)

| # | Question | Default if not answered |
|---|---|---|
| 1 | Under Learning rate the mock-up shows a "usual range" bar. The schema has `min` and `max` only, no usual range. Add a range per setting, or leave the bar out? | Leave it out. Revisit after 5.0 as its own feature. |
| 2 | The mock-up says "Average 0.084, still falling" under Loss. The app serves the average, not a trend. | Show the average only; no trend words. |
| 3 | Each recommendation card has a small drawing. `offers` carries text only. | Draw the six most common ones in the client (resolutions, auto crops, rank, steps, learning rate, batch size); every other recommendation shows the before and after values as two chips. |
| 4 | Option C's run headline ("Training is 40% done", save points on the bar) was liked in review but is not part of B. | Not included. Say so if you want it added to phase 4. |
| 5 | Light theme: same structure with light values. | Yes, built in phase 6, before 5.0. |
| 6 | Classic UI: untouched by all of this. | Yes. |

## Rules for every phase

- **Tokens first.** `web/src/guide/tokens.css` is a copy of the design guide and must not be edited by hand; the
  raw-colour test (`tests/test_web_build.py`) allows colours only in `web/src/guide/`. Every new value goes into the
  guide, then the file is copied again.
- **One phase, one pull request**, shipped as `.claude/ship.json` says: tests, `npm run build` so `web/dist` and
  `BUILD_STAMP` match, version bump (feature-minor), wiki pages, merge, tag.
- **Contract and feature map move with the code.** Each phase lists the sections of `new-ui-contract.md` it rewrites.
  `new-ui-feature-map.md` gains one row per phase under a new heading "Overhaul (before 5.0.0)", and its line 5
  ("Every row must be done before the new UI becomes the default") then covers them.
- **Acceptance for a screen:** side by side with its canvas board at 1280, 1440 and 1920 wide and on a phone
  (390 x 844): nothing cut off, nothing overlapping, no sideways scroll, text contrast at least 4.5:1, every control
  reachable by keyboard with a visible focus ring, in both themes once phase 6 lands.
- **Behaviour does not change.** The existing Vitest and pytest suites keep passing without their assertions being
  weakened. A test that pins the old frame (see phase 1) is rewritten for the new frame, never removed.
- **Screenshots** in `docs/screenshots` and the wiki are retaken in the phase that changes the screen.

## Phase 0: the guide and the tokens

Goal: every value the Rail look needs exists as a token, in dark and light. No screen changes yet.

- In the design guide ("RulZ AI Tools"), add:
  - Surfaces for the comfortable density: page, rail, panel, raised panel, border, control border, with light
    values chosen to the same contrast steps.
  - Type: `--text-body` 16 px, `--text-hint` 15 px, `--text-page-title` 34 px, `--text-section-title` 28 px,
    `--text-card-title` 24 px, `--text-label` 18 px semibold, `--text-number` 28 px (key numbers), small labels 14 px.
    Nothing under 14 px except keyboard hints.
  - Sizes: `--control-md` 48 px, `--control-lg` 58 px, rail width 256 px (72 px collapsed), rail row 52 px,
    `--icon-md` 20 px, `--icon-lg` 24 to 26 px, radii 12 / 16 / 18 px.
  - Section tints: a fill and an icon colour per section, from chart 1 to 6 plus neutral, in both themes, each icon
    colour at least 4.5:1 on its fill.
  - State fills used by the ticket: ok, warning and disabled-primary.
  - The wording of decision 1 above.
- Copy the export to `web/src/guide/tokens.css` and `components.css`; update the header comment's date.
- Tests: `tests/test_web_build.py` stays as it is. Add a Vitest check that every token the app's CSS reads exists in
  both themes.
- Ships as a patch release with no visible change (the new tokens are not used yet).

**Done in 4.129.2.** What was built, where it differs from the list above:

- The guide keeps its compact values (the launcher and the other apps read them), so the comfortable set has its own
  names:
  - `comfortable-bg`, `-rail`, `-panel`, `-panel-2`, `-hover`, `-border`, `-border-strong`, `-text`, `-body`,
    `-muted`, `-faint`;
  - type styles `comfortable-page-title` (34 px), `-section-title` (28), `-card-title` (24), `-dialog-title` (22),
    `-number` (28), `-label` (18), `-nav` (17), `-body` (16), `-button` (16), `-hint` (15), `-caption` and `-badge`
    (14), `-code` (14), `-kbd` (13);
  - sizes `comfortable-control-sm` / `-md` / `-lg` (40 / 48 / 58 px), `comfortable-icon-sm` / `-md` / `-lg` (16 / 20 /
    24 px), `comfortable-radius-sm` to `-2xl` (6 / 10 / 12 / 16 / 18 px), `rail-width` (256 px),
    `rail-width-collapsed` (72 px), `rail-row` (52 px).
- One attribute switches the density on: `data-density="comfortable"` on `<html>`. The rule is in the guide's
  component stylesheet (`guide/components.css` here) and points `--bg`, `--panel`, `--text`, `--control-md`,
  `--text-body` and the rest at the comfortable tokens, so existing rules follow without being rewritten. Phase 1 sets
  the attribute.
- Section tints: `tint-blue`, `-amber`, `-orange`, `-violet`, `-teal`, `-pink`, `-neutral`, each with `-bg` and `-fg`,
  and a `SectionIcon` part (`.rz-tint`) in the guide. State fills: `ok-bg`, `ok-text`, `warn-bg`,
  `accent-disabled-bg`, `accent-disabled-fg`. The selected fill is the existing `accent-soft`.
- The outline of inputs (`comfortable-border-strong`) is a step brighter than on the boards, so that it reaches 3:1
  on the page and on panels.
- Every new text and icon colour was checked by script in both themes (4.5:1 for text, 3:1 for marks and outlines).
  The light values are a first pass; phase 6 tunes them on a real screen.
- The comfortable set, the section tints and the state fills were in the app's copy from this release, but did not reach
  the live guide until 2026-12-19, when the guide took this UI as the standard look for every app. `chart-1` to
  `chart-6` were already in the guide, with the same values (since 2026-12-11).
- The guide's page produces `tokens.css` only when a person saves there, so the copy is now made from the guide's
  `tokens.json` by `web/scripts/guide-tokens.mjs` (it reproduces the 2026-12-06 export exactly), and
  `guideTokens.test.ts` checks the result.

## Phase 1: the frame (rail)

Goal: every page sits in the new frame at the new scale. Page contents are restyled only by what the tokens give
them; their layouts come in later phases.

- `App.tsx`: the `rz-head` block (top bar and `GpuBar`) becomes a `Rail` component beside `main`. `#root`'s grid in
  `styles.css` goes from rows to two columns.
- New `Rail.tsx` built from what exists: `Brand`, `Tabs` (now vertical, icon and name), the pill's model
  (`pill.ts`, unchanged) drawn as the running card with a ring, `gpuBarModel` (unchanged) drawn as meters,
  `SearchLauncher`, help, theme, `SettingsMenu`, and the machine chip (free disk, credit).
- `components.tsx` / `styles.css`: buttons, inputs, switches, selects, chips, badges and cards take the new sizes.
- **Narrower windows** (replaces the step list in the contract's frame section):
  - 1240 px and wider: full rail.
  - 700 to 1239 px: the rail collapses to 72 px (icons with tooltips, names kept for screen readers; the running
    card becomes the ring alone; meters and search become icons).
  - Below 700 px: as today, the places in the bottom bar and a slim top bar with the pill. Unchanged.
- Tests: `gpuBar.test.tsx` and `pill.test.ts` keep their model assertions; markup assertions move to a new
  `rail.test.tsx` (places, current place, running card states idle / running / failed / queued, collapsed rail keeps
  accessible names). `route` and `router` tests are untouched.
- Contract: rewrite "The frame (front end, release 1)" (top bar, run pill, narrower windows). The phone paragraph
  stays.
- Wiki: the RulzTrainer page that describes the new UI's layout, with new screenshots.

Done in 4.130.0.

<details><summary>What was decided while building it (4.130.0)</summary>

- One set of elements serves all three widths: `Rail.tsx` renders the brand, the places, the running card, the
  meters, search and the foot once, and `styles.css` lays them out as the 256 px rail, the 72 px rail (700 to
  1,239 px) and the phone's top bar. The phone's wrapped strip of GPUs and memory (`GpuBarView`) is kept as it was.
- The running card and the meters are the part that scrolls in a short window; the places, search and the foot stay.
  The free disk space is pinned at the foot of the meters, because with many GPUs it would otherwise scroll out of
  sight and its warning matters most. On a vast.ai instance the drive icon that opens Downloaded models sits beside
  Help.
- The comfortable density is switched on by `data-density="comfortable"` in `web/index.html`. On a phone the page
  title and card title use the next size down (a 24 px card title broke run names in the middle).
- **Page rules name the window, and the page is now the window less the rail.** Each desktop-range rule was moved to
  the window width at which the page is as wide as before (`T + 72` px beside the narrow rail, `T + 256` px beside the
  wide one): Train's narrower columns (page below 1,200 px) and its summary bar and sheet (page below 1,000 px, also
  in `TrainPage.tsx`), Compare's two chart columns (below 1,400 px) and single column (below 768 px, also in
  `ComparePage.tsx`), the LoRA tools' control grid, and the test results grid.
  - Container queries were not used: a container would capture the fixed overlays inside the page.
- Overlays that cover the page start at `--frame-top` / `--frame-left` (the Help panel, the Train summary sheet, the
  dataset sheet, the GPUs filters).
- Two pages needed more than a moved rule, because the larger controls no longer fit beside the rail:
  - **Runs list:** the name column has a floor (it used to shrink to one letter a line), cells are tighter and the
    adapter may wrap when the page is narrower than 1,200 px, and the row menu and queue buttons stay at the right
    edge when the table scrolls sideways. The table fits without scrolling from a 1,280 px window up; at 1,240 to
    1,279 px and below about 1,100 px it scrolls sideways a little. Phase 4 replaces the table.
  - **Run Overview:** the pictures go under the charts when the page is narrower than 1,600 px, which is every window
    below 1,856 px (it was 1,100 px). Beside the pictures the six number tiles broke their numbers in two. In a wider
    window they stay side by side and a long learning rate still wraps ("9.10e-" / "05" at 1,920 px). Phase 4 redraws
    the tiles.
- Left as it is until its own phase: every page rule that names a size in pixels (the Runs table's 13 px text, the
  run page's tiles, most of Train's rows). Those pages now mix old small text with the new large controls.
- The first-run guide, the GPUs page's note and two help topics said "top bar"; they now name the rail.
- Tests: `rail.test.tsx` (26 tests) holds the frame's markup and the width rules.
  - The old frame had no markup tests of its own; the assertions that named it moved one for one: `helpUi.test.tsx`
    reads `Rail.tsx` for the phone's Help topics button, `parityB.test.tsx` expects the GPUs page's new sentence,
    `trainInteract.test.tsx` checks the summary bar at a 1,071 px window and the three columns at 1,072 px (it was
    1,000 px), and the three Train test files that relied on the test browser's 1,024 px window now set a 1,280 px
    one.
  - `guideTokens.test.ts` now checks that `index.html` sets the density, and that nothing else does.
- Screenshots: `docs/screenshots` held only classic UI pictures, so none had to be retaken; `08-new-ui-rail.png` is
  new and shows the rail beside the Runs list (made-up runs from `web/dev/mock-server.mjs`).

</details>

## Phase 2: Train, Guided (board B1)

- `TrainPage.tsx`: page header ("Train a LoRA", one line under it, the Guided / All settings switch at the right).
- `GuidedView.tsx`:
  - The eight steps as a path across the top: an icon node per step with its name and current value, the current
    step ringed in red, a step that blocks Start in amber, a Start flag at the end. Each node is a link to its step.
    Values come from the summary the page already holds.
  - Step 1: three picture-led tiles (Character or person, Style, Object) and the five likeness-cover diagrams.
    The drawings are SVG components in the client, coloured from tokens.
  - Recommendations as cards, three to a row, "Apply all N" in the heading, "Show N more" under them
    (open question 3 for the drawings).
  - Steps 2 to 8 use the same card: icon square in the section's tint, title, the step's controls as setting tiles
    (phase 3 builds the tile; until then they keep their rows at the new scale).
  - Recipes: a card under step 1, as today, restyled. Run as (one run / several seeds): a card after step 8,
    restyled. Neither moves.
- `TrainSummary.tsx` becomes the "Your run" ticket: job name, output folder (collapsed under the name, one click to
  edit), a row per part with a tick or an amber mark, "Show everything that will run" opening today's full list,
  issues as amber or red lines with their links, the three estimates as tiles, one status line, Start, then
  Add to queue, Config and Send to vast.ai as three labelled buttons.
- Below 1240 px the ticket becomes the bar-and-sheet the phone layout already has.
- Steps line: the text the server already sends (`notes.steps`, "About N epochs: ..."), not new wording.
- Tests: `guidedInteract.test.tsx`, `runAs.test.tsx`, `guideModel.test.ts` keep passing; add tests for the path
  (values, blocked step, links) and the ticket's states (missing dataset, ready, checking, sending).
- Contract: "The page (`/app/train`)" layout bullet and the Guided page notes. No API change.

Done in 4.131.0.

<details><summary>What was decided while building it (4.131.0)</summary>

- `trainParts.ts` is the one place that turns the draft into the words of the path and of the ticket (a part's
  icon, tint, short name, value and state), so the two can never disagree. It reads the draft the page already
  holds, not the summary: the summary's rows are sentences without a key, and the draft answers before the summary
  does.
- A step is amber from the draft's keyed issues, and Dataset also while no folder is picked. The summary's own
  issues carry no setting, so they cannot be pinned to a step; they stay in the ticket's issue list, and the
  ticket's part rows are the way to each step (the board drew a link on each issue line).
- The path's nodes are buttons, not links: they scroll to the card and focus it, and the address stays as it is.
  The Start flag opens the sheet where the ticket is a sheet, and focuses Start where it is a column.
- The estimates are three stacked tiles holding the server's sentences. The board drew three numbers side by side;
  the server sends no numbers, and cutting a number out of a sentence would lose its "about", its range and its
  "unknown".
- The button keeps its name "Apply recommended (N)" (the board said "Apply all N"): the dialogs, the Undo line and
  the help topics all use that name.
- Three recommendations show, the rest are behind "Show N more". Drawings exist for the picture sizes, the crops,
  the rank, the steps, the learning rate and the batch size; any other recommendation is a card without one.
- The ticket is a sheet below a 1,240 px window (the plan's number).
  - In the column, its foot (status line, Start and the three buttons) never leaves the window: the page measures
    where the column starts under the path and caps the ticket's height by it.
  - On a 864 px high window that leaves the ticket's top short until the page scrolls past the path; in a window lower
    than 860 px the path's nodes are smaller.
  - Measured: the foot fits whole at 1366 x 650; at 1280 x 600 the ticket itself scrolls 45 px to show the three lower
    buttons until the page has scrolled past the path.
- The page's own text sizes moved to the type tokens (`train.css`, `trainHelpers.css`), so All settings reads at
  the new scale too; its layout (outline, cards, rows) is phase 3's.
- The bar says "Ready" with "and N notes" when a run can start and only notes are left; it used to show the first
  note cut short.
- New files: `GuidedPath.tsx`, `GuidedArt.tsx` (every fill and stroke a token, checked by a test), `trainParts.ts`,
  `guided.css` (the Guided page, the ticket, the bar and the sheet, moved out of `train.css`).
- Tests: `trainParts.test.tsx` (27 tests) for the part values, the path's markup and states, the drawings and the
  ticket's states. Assertions that named the old page moved one for one: the title is "Train a LoRA" and the
  ticket's heading "Your run" (`trainInteract.test.tsx`), the bar is checked at 1,239 px and the columns at
  1,240 px, and `rail.test.tsx` and `trainCss.test.ts` read `guided.css` for the rules that moved there.
- Left for later: toasts still open over the ticket's foot at the bottom right (phase 6); a list value in a
  recommendation still reads "1 item".
- Screenshot: `docs/screenshots/09-new-ui-guided.png` (a scratch dataset of made-up pictures).

</details>

## Phase 3: Train, All settings (board B2)

- Section strip: eight tiles across the page (icon in the section's tint, name, count, "N yours"), wrapping on
  narrow windows; replaces the left outline. The address keeps holding the open section, as today.
- Sub-groups as tabs under the section title, each with its count; one sub-group open at a time, the address keeps
  holding it. "Open all" stays as a button for people who want the long page.
- `SettingsPage.tsx` / `TrainControls.tsx`: the **setting tile** (label, "Yours" mark with reset, control, hint, the
  engine's note, "Not saved" line, greyed while disabled), two to a row, a wide tile for row editors, choices with
  many options and text areas.
- Drawn controls, all presentational: stepper for small whole numbers, a curve button per choice for the learning
  rate schedule, a ramp beside warm-up steps. A drawn control is used only where `controls[key]` allows it
  (`kind`, `min`, `max`, `step`, the options); everything else keeps its plain control.
- "Find a setting" is the existing search, drawn large at the top of the page.
- The first tiles of a sub-group are the ones `level` marks as basic; the rest sit behind "Show N more in this
  group" (today's order and levels, no new field).
- `TrainBlocks`, `TrainComposite`, `SettingExtras`, `BlockPicker`, `PathBrowse`, `RefsFromDataset` and the dataset
  rows: restyled at the new scale inside wide tiles; no new layout.
- Tests: `settingExtras.test.tsx`, `extras.test.tsx`, `cardBlocks.test.ts`, `parityB.test.tsx`, `sliceJ.test.tsx`
  and the conflicts tests keep passing. The targets in the contract ("a section with its sub-groups closed is at
  most two screens, an open sub-group at most one") are measured again at the new scale and the numbers in the
  contract updated to what is true.
- Contract: the layout bullet of "The page (`/app/train`)" (outline becomes strip and tabs).

Done in 4.132.0.

<details><summary>What was decided while building it (4.132.0)</summary>

- No "Show N more in this group". The settings list has no "basic" level (the levels are guided, all, experimental
  and config), and the big groups are already cut into a main block and named folded blocks (`cardBlocks.ts`,
  4.129.0). A second fold would hide the same settings twice, so the blocks stay as they are, drawn as cards.
- The open section's tile has the chosen look (accent border and fill), never a border in the section's tint: red
  stays the one colour that means "chosen" (decision 1).
- The tabs are disclosure buttons (`aria-expanded`), not a tab list: more than one group can be open (Open all, or
  a jump into a closed group), and pressing the open one folds it. A closed group's one-line summary, which the old
  cards printed, is the button's tooltip.
- The hint is printed in every tile (the rows had it for screen readers and in the (i) tooltip only). It is what
  makes a tile readable without opening anything, and it is why an open group is longer than before.
- The stepper's rule reads the settings list, not the control: the server's controls rarely give `min`, `max` or
  `step`.
  - A whole-number setting whose own value is 1 to 12 gets it; Rank (16) and Steps do not, and neither does an "every
    N" whose own value is 0, where 0 means off.
  - Where the control gives no `min`, the buttons stop at 1 (the server takes a batch size of 0 without a word), or at
    0 where the setting's own text gives 0 a meaning or the setting is on a short list of the page's own (Feather: 0
    is hard edges, which its hint does not say). Typing in the box is not limited.
- The learning-rate "usual range" bar is left out (open question 1: no ranges exist in the data).
- Drawn controls are used in the tiles of All settings only. Guided's cards, the extras, the race editor and a
  run's Settings view keep the plain control.
- A setting and what hangs under it are one cell of the grid, so a readout (the steps in epochs, the sample size,
  the clean-end presets) is always under its own tile, and a helper that needs room (a probe prompt's presets, a
  check button) takes the whole row with its setting. A first try put the readout in the next cell; in a
  four-column window it ended up under another setting.
- The strip is compact (icon and a short name, no counts) in a window lower than 900 px, so a laptop keeps its room
  for settings; a full-HD screen with the browser's bars (about 950 px) shows the full tiles. On a phone the
  sections stay a list and a section a screen of its own.
- The targets were measured and the contract now holds the numbers: a section with its groups closed fits one
  screen; an open group is at most about 2.6 screens at 1600 x 960 and 2.1 at 1920 x 1080. The old target of one
  screen for an open group is not met by 15 of 26 groups at 1600 x 960.
- Found on the way and fixed: a jump from search to a setting in another section put the focus on it and then scrolled
  the section back to its top, and on a phone moved the focus to the section's title.
  - The section now leaves the scroll and the focus alone when a setting was just found.
  - And the screen-reader-only texts of the settings were placed in the page, not in the settings column, which made
    the page taller than the window: a jump could then scroll the whole frame up. The column is now their box
    (`.tp-main { position: relative }`).
- New files: `allSettings.css` (the strip, tabs, tiles and drawn controls; the All settings rules moved out of
  `train.css`), `SettingArt.tsx` (the curves and the ramp; every stroke `currentColor` or a token).
- Tests: `allSettings.test.tsx` (15 tests: the stepper's rule and floor, the drawings, where drawn controls are
  used, the width rules) and 11 more in `trainInteract.test.tsx` (strip, tabs, a jump that opens a second group, the scroll
  after a jump, the drawn controls' requests). One existing test changed one for one: a tile's hint is printed and
  describes the control, where a row's hint was read out only.
- Left for later: the ticket's long sentences in the estimates and toasts over its foot (phase 6).
- Screenshot: `docs/screenshots/10-new-ui-all-settings.png` (a scratch dataset of made-up pictures).

</details>

## Phase 4: the run page (board B3) and the Runs list

- `RunPage.tsx`: header (back, name, state badge, where it runs, Stop and save, Kill, more), the views as pills.
- `Overview.tsx`: a band with the progress ring, step, time left and the model line; four key numbers (likeness with
  best step, face and body, loss with average, learning rate with stage) each with its icon; then "Newest pictures"
  (samples large, probes with their score); then the Likeness and Loss charts side by side. Clarity keeps its tile
  when the run has it.
- `PicturesView`, `ChartsView`, `MapsView`, `LogView`, `FilesView`, `RunSettingsView`: restyle only.
- `RunsPage.tsx`: rows become cards at the new scale with a small ring for running rows and a thumbnail when the run
  has pictures; grouping, filters, ticks and row menus unchanged.
- Charts: axis text 14 px, line widths and the best-point marker from tokens (`chartOptions.ts`, `chartColors.ts`).
- Tests: `runsListKeep.test.tsx`, `runsParity.test.tsx`, `statusModel.test.ts`, `clarity.test.tsx` keep passing; add
  a test for the overview band's states (setup, running, finished, failed).
- Contract: the "Pages" notes of phase 2 (run page layout).

Done in 4.133.0.

<details><summary>What was decided while building it (4.133.0)</summary>

- The pills are above the band, not under it as on the board. The band is the Overview's; the other six views show
  one progress line in its place. With the band above the pills, either it would take a third of every view (the
  log would keep under half a laptop screen) or the pills would jump when the view changes. The header and the
  pills stay; the band scrolls with the Overview.
- The Overview is one column that scrolls, in every window. Before, a window from 1856 px fitted everything in one
  screen and smaller ones scrolled; now a window from 1856 px puts the newest pictures in a column beside the band
  and the charts (a full-HD window still shows all three at once), and the rest scrolls.
- The Step and Stage tiles are the band's left half (the step is the headline, the stage a line under the time
  left), so the four tiles are Likeness, Face and body, Loss and Learning rate. The working rate stays under the
  learning rate; the stage is not there, as the board had it, because a stage's line can be long ("Caching pictures
  3 of 62 · for 2 min · resolution 1024") and the tile is the narrowest place on the page.
- "Face and body" shows the two numbers with their names ("Face 78.7", "Body 52.0"), not "58.0 44.3, Face, then
  body" as on the board: a number with no name beside it is one more thing to work out.
- No words that are not in the data: the board's "still falling" under Loss is left out.
- The ring is green when the run finished, amber when it failed, grey when it stopped. A run with no total has no
  ring (a ring at 0% would be a wrong number).
- Below 1456 px the band's halves stack. Side by side, five tiles in the right half were 150 px wide at 1280 px and
  broke the learning rate in two.
- The Runs list has no thumbnail. The list's rows carry no picture, the server would have to add one, and a request
  per row is not worth it for a small square. Open question for 5.0: a `thumb` field in `GET /api/v1/runs`.
- The Runs list keeps its table (ticks, the queue's drag and drop, the sticky header and menu cell), drawn as card
  rows. Where, Adapter and Started were columns; at the new text size nine columns left the name 100 px in a
  1440 px window, so the three are a line under the name. On a phone the cards keep their four facts.
- Chart text takes the caption token's size at run time. The guide has no token for a line's width or a marker's
  size, so those stay numbers in `chartsModel.ts` and `chartOptions.ts` (the main line 3 px, the others 2 to 2.5,
  the best ring 14 px); a guide token would need the guide changed first, and nothing else would use it yet.
- Face and body, and the smoothed loss, take `--chart-1` and `--chart-2` (the board's blue and orange). They were
  grey with dash patterns until the guide had chart colours.
- Compare's charts and the scoring's score by step are made by the same builder, so their axis text is 14 px too.
  Compare's own name labels at the lines' ends and the experiment's dot chart (it draws its own axes) stay 11 px
  until phase 5 restyles Compare.
- "Stop" is "Stop and save" (the board's words; the tooltip already said so). Kill is unchanged.
- On a phone the whole run page scrolls, the header with it: the header with the pills is 270 px, which left the
  view 340 px of an 844 px phone. The log keeps its own box (70% of the window's height) so "Follow the end" works.
- Found on the way and fixed: a screen-reader-only text in the Overview was placed in the page, not in the view,
  and made the page taller than a phone's window (the same fault as in phase 3); the view is now its box. A menu
  item that is a button was 13 px while one that is a link was 16 px (`runs.css` won over the density's rule).
- Contrast was measured this time (every text in the page against what is behind it, both themes, the Runs list and
  the run's seven views): four places were under 4.5:1 and are fixed.
  - The green badge's word ("Running") was 4.3:1 and the amber badge's ("Paused") 4.2:1 in the light theme; each now
    takes its text token (`--ok-text`, `--warn-text`).
  - The count on a pressed chip was white on a paler red patch (4.0:1) and now has a ring and no patch. A race's
    dropped configuration was at 75% opacity (3.7:1 in the light theme) and is now quieter by its colours and a dashed
    edge.
  - The badges and the chip are parts of the guide (`guide/components.css` is a copy, so the fix is in `styles.css`);
    they should go into the design guide. Text drawn inside a chart or on a picture is not measured by this.
- `scripts/demo_runs.py serve` (the real server over made-up runs, tests, a made-up vast.ai) is the better test bed
  for pages the mock server does not know: the runs on an instance, Compare's experiment and scoring charts and
  the amber badge were seen there. Phase 5 uses it.
- A text box or a select the keyboard reached changed only its border's colour (1 px); it now has the 2 px ring
  the buttons have, drawn over the border. This is on every page (seen on Train and on the Runs list, both themes).
- The mock server can show a run while it sets up or counts its own work (`/mock/phase?p=setup|setup0|count|train`),
  which is how the ring's turning and setup states were seen.
- A build fault found by CI on Windows: the model was first named `runBand.ts` beside `RunBand.tsx`. Windows takes
  the two for one file and the build failed there (Linux built it). It is `runBandModel.ts`, and
  `fileNames.test.ts` fails when two modules differ only in letter case.
- New files: `runPage.css` (the run page, the Overview and the viewer; moved out of `runs.css`), `runBandModel.ts` and
  `RunBand.tsx` (the band and the line).
- Tests: `runBand.test.tsx` (14: the model in every state, the band and the line drawn from it),
  `fileNames.test.ts` (1) and `typeScale.test.ts` (3: the redrawn pages' stylesheets set no font size in pixels and use only type tokens the
  guide declares). No existing test changed, except that a test's hand-made chart colours gained the new text size.
- Screenshots: `docs/screenshots/11-new-ui-run-page.png`, and `08-new-ui-rail.png` taken again because the Runs
  list beside the rail changed (the repo's mock server: made-up runs, coloured squares for pictures).

</details>

## Phase 5: the other pages (restyle, same layout)

No new designs; each page takes the frame, the scale, cards and the setting tile, and is checked against the
acceptance rule.

| Page | Files | Note |
|---|---|---|
| Compare, Blind compare, Your votes | `ComparePage`, `Compare*.tsx`, `BlindCompare`, `YourVotes`, `compare.css` | Slot colours stay chart 1 to 6 |
| Test LoRAs | `TestPage`, `TestLoras`, `TestParts` | |
| Datasets | `DatasetsPage`, `DatasetPage`, `DatasetPanels`, `DatasetParts`, `datasets.css` | Photo grid gets larger thumbnails |
| GPUs and vast.ai | `GpusPage`, `GpusRent`, `GpusInstances`, `GpusMore`, `Fleet*.tsx`, `Remote*.tsx`, `Send*.tsx`, `gpus.css` | |
| Settings | `SettingsPage` (app settings), `KeysSection`, `ModelsPanel`, `ComfyFolder` | |
| Dialogs, toasts, help, search, first run, viewer | `RunDialogs`, `HfDialog`, `Toasts`, `HelpPanel`, `Search`, `FirstRun`, `Viewer` | First run gains the three picture tiles from Guided |

This phase can ship as two or three pull requests if it grows.

It ships as three:

| Release | Pages | State |
|---|---|---|
| 4.134.0 | Compare, Blind compare, Your votes, Test LoRAs (panel and page), Average, Score sample folders, Pick this file | done |
| 4.135.0 | Datasets, GPUs and vast.ai, Send, the folder browser | done |
| 4.136.0 | Settings, dialogs, toasts, help, search, first run, the viewer; the small icon button becomes 40 px everywhere |done |

Done in 4.134.0 (the Compare pages).

<details><summary>What was decided while building it (4.134.0)</summary>

- The fixed font sizes of `compare.css` (28) and `raceExtras.css` (4) are type tokens now: 11 to 12.5 px became the
  caption (14), 13 px the UI size (15), 14 px the body (16). `tests.css`, `extras.css` and `intruder.css` had none
  left. All five are in `typeScale.test.ts`'s list.
- What the larger text needed: charts 260 px high (210 before; `CHART_H` and `.cp-plot` must stay the same number),
  the tables beside them the same, the run chips 40 px high, the score-by-step chart 260 px.
- The name at the end of a chart's line is the caption size. At 14 px sixteen characters would take 150 px of a
  chart; the name is cut at 14 characters in 136 px of room. No test of the label rule changed.
- The experiment's dot chart drew its own axes at 11 px; it takes the caption size like the other charts, with a
  60 px band per arm (52 before).
- A side panel's title was smaller (18 px) than its sections' headings (24 px). The title is the card title now and
  a section's heading the label size.
- Tick boxes and radio buttons in the panels are 20 px; the browser's own 13 px box was the smallest target on the
  page.
- A test's page takes the run page's header (back button, the name as the page title). Its grid's columns were a
  fixed 164 px; they are at least 180 px and grow to 320 px, so a test of two files shows them large.
- The blind view's X and Y marks and its vote buttons are larger: they are what that screen is for.
- A run at its last step with no time estimate said "Time left unknown" while it saved; it says nothing now
  (`runBandModel.ts`; the words are unchanged everywhere else).
- Contrast: one place under 4.5:1, the small line under a file's name on the picked row of Pick this file in the
  light theme (4.4:1); it is `--muted` now.
- The check now looks inside dialogs and side panels too (the earlier one read only the page under them), and it
  runs against `scripts/demo_runs.py serve`, which has runs, an experiment, votes, tests in every state and a
  scoring.
- Found and not changed: in the dark theme a primary button under the pointer (`--accent-hover`) carries its white
  word at 3.8:1. It is the guide's colour for every primary button; it belongs to the design guide and to phase 6.
- Not tried: a test on a real instance, a real scoring or averaging run (the demo's are made up), and a blind
  session over real pictures (the demo's are 96 px squares, drawn at their own size in the blind view).
- Left over from 4.133.0 and put right here: the rule of the small memory bar of a GPU chip was lost when the run
  page's styles moved (it shows nowhere at present, the phone's bar hides it), and the view's box kept a class
  with no rule.

</details>

Done in 4.135.0 (Datasets, GPUs and vast.ai, Send, the folder browser).

<details><summary>What was decided while building it (4.135.0)</summary>

- The fixed font sizes of `datasets.css` (16), `gpus.css` (22) and `pathBrowse.css` (6) are type tokens, by the
  same rule as 4.134.0, and the line heights that were written for the old sizes went with them. The three files
  are in `typeScale.test.ts`'s list. Send's and the Fleet queue's rules (`sd-`, `fq-`, in `train.css` and
  `runs.css`) were already tokens.
- The plan's one design note for this part, larger thumbnails: a dataset's card is 320 px wide at least (260
  before) and its strip of pictures 120 px high (64 before). The picture grid of a dataset's page was already
  large (four columns of about 250 px at 1,440 px) and keeps its Columns choice.
- A fault from 4.131.0 found here: the GPUs page's root class was `.gp`, and so is the Guided page's path of steps.
  The GPUs page wore the path's border, fill and padding. Its root is `.gp-page` now, and `classNames.test.ts`
  fails when two style sheets give one class its plain rule (three meant cases are listed in it).
- A fault older than the overhaul: the folder browser asked for 44rem inside a dialog of 600 px (520 px before the
  overhaul), so its list and its path box were cut off at the right edge with a sideways scroll bar. The dialog is
  as wide as the browser needs now. The check reports sideways scroll inside a dialog or side panel from here on;
  no other dialog had any.
- Send to vast.ai: the plan's parts ran into each other, a heading close under the text before it. The parts
  are a stack now, a section's heading is the label size, and the empty list of offers no longer draws a line
  under the "Find offers" button.
- A caption box of a dataset's page showed focus by its border's colour alone; it has the inputs' ring now.
- In the dataset panel that opens from Train (780 px, four columns) the larger text wrapped the look score under
  the picture's name; the score stays on one line and the name is the part that is cut.
- Contrast: one place under 4.5:1, the amber "!" mark of the Your run ticket in the light theme (4.4:1,
  `--warn` on `--warn-bg`); it is `--warn-text` now. It was seen because the ticket is open under the Send dialog
  on a narrow window.
- Every click on GPUs, Rent, Send, Stop, Destroy and the rest was made on `scripts/demo_runs.py serve` only, whose
  vast.ai is `scripts/demo_vast.py` (no network; it refuses any key but its own made-up one). No dialog's last
  button was pressed.
- Found and not changed: a run at step 399 of 400 reads "100%" in the Runs list, the band and the rail (the share
  is rounded to the nearest whole number). It is the same rule in four places; it is one for phase 6.
- Not tried: a real vast.ai account or instance, a real rent, send, upload or download, a real dataset of photos
  (the demo's are flat colour squares), the Check and the Look scan with their models loaded (the demo loads
  none), an upload into a dataset, a Send that goes through (the demo's draft has no dataset, so the plan stops at
  "This cannot be sent yet", and no progress card of a send was seen), the Delete dataset dialog (the demo refuses
  the request before it; Remove from list and Forget use the same dialog and were seen), the file browser on a
  phone, and the native folder dialog of a PC (the in-page browser was the one seen).
- For 4.136.0: the "Ctrl K" hint in the All settings search box is 13 px (`.rz-kbd`); it goes with the search.
- Seen on Train while its style sheets were re-checked: the "!" flag of the path of steps was 12 px on a phone
  (14 px now, in the same 18 px flag), and the label of a greyed-out setting (one that does not apply, 55% opacity)
  is 4.2:1 in the light theme. A greyed-out setting is an inactive control, so it stays; it is one to look at in
  phase 6 with the light theme.

</details>

Done in 4.136.0 (Settings, dialogs, toasts, help, search, first run, the viewer).

<details><summary>What was decided while building it (4.136.0)</summary>

- The last fixed font sizes are type tokens, by the same rule as 4.134.0: the Settings page's and the dialogs' (`st-`,
  `md-` in `runs.css`, 8), the Help panel's, the search's and the first-run guide's (`help.css`, 11), the block
  picker's (`blockPicker.css`, 3) and four in `styles.css` (below).
  - `typeScale.test.ts` no longer has a list: it reads every style sheet in `web/src`, so a new one is checked too. It
    also catches a size written inside the `font` shorthand; the two that exist are drawn "!" marks of 14 and 15 px
    and are named in it.
- A fault of the check itself, found here: it measured the page's body (`#rz-main`) or the open dialog, and so never
  the rail, the phone's bars, a menu or the Help panel.
  - Three texts outside the body were under 14 px and had passed the checks of every release before this one: the
    names of the phone's bottom bar (11 px, older than the overhaul), and in the collapsed rail the count on Runs and
    the percent in the ring (12 px each, from the rail's release, 4.130.0).
  - All three are the caption size now, and the "Ctrl K" hint (13 px in the guide's sheet) with them. The check
    measures the whole window from here on; the final sweep of this release ran that way over every page of phases 3
    to 5.
- The bottom bar's names at 14 px: all five fit a 320 px phone on one line (the longest, "Compare", has 4 px to
  spare), with the letters 0.01em closer. The collapsed rail's ring is 56 px (48 before) so "100%" fits at 14 px.
- The plan's line for this part, "the small icon button becomes 40 px everywhere": `.rz-iconbtn--sm` is the small
  control height (28 px before).
  - It is the button of a setting's (i), an instance's menu, the chart and picture tools, the toasts' close and the
    small buttons of Compare, Datasets and Test LoRAs.
  - A setting's (i) reaches 6 px over what is around it instead of taking 12 px more room, so no label line and no
    tile changed height; on the desktop Train page the picture before and after differs only where a number changed.
  - On a phone's Train page it stays the large control height in its own room, as before (the reaching-over is
    switched off there). A test fails when a sheet sizes it with anything but a control token.
- The plan's design note for this part, "First run gains the three picture tiles from Guided": the step "Guided or
  All settings" draws Guided's three goals with Guided's own pictures (`GoalArt`), each with its name under it
  (the pictures also say what they show to a screen reader). The dialog is 600 px wide for them (520 before). They
  are not buttons: the guide explains, it does not start a draft.
- A stale sentence, found while reading the guide: its first step still said "The tabs along the top are where
  everything lives", which stopped being true with the rail in 4.130.0. It says the left rail, along the bottom on
  a phone.
- A keyboard fault older than the overhaul, found by the Tab walk: the picture viewer called itself a modal dialog but
  only moved the focus in.
  - From its last button, Tab went to the page hidden under it (the first stop was a button of the Pictures view
    nobody could see).
  - It uses the shared `useModal` now, like every dialog: Tab goes round inside it, the page behind is inert, Escape
    closes it and the focus goes back to the picture that opened it.
  - It is the same viewer on a run's Overview and Pictures, in Compare, on a test's page and on a dataset's page.
  - A video's player counts as a stop in every modal from here on (`video[controls]` in the hook's list): without it
    Tab would have turned round before the player on the last video of a set.
  - The demo has no video that plays, so that part is covered by a test and was not seen in a browser.
- The search's typing box has had no focus ring since 4.102.0 (it fills its bar, and a ring there is a frame round
  the whole top of the palette). The acceptance rule asks for a visible sign on every stop, so the bar draws a 2 px
  accent line under itself while the typing box holds the focus. The Close button beside it keeps its ring.
- One selector had to be written without the density attribute: a rule in `styles.css` that began
  `[data-density="comfortable"]` (to outweigh the guide's own rule for the key hint) failed `guideTokens.test.ts`,
  which keeps that attribute to one meaning in one place. The rule names the two boxes the hint sits in instead.
- Not changed in the Help panel: the words. A topic still says Guided is "a wizard-like path" and one is titled
  "Guided setup (the Wizard)". The manual's text is in no phase of this plan; it is one to raise for phase 6.
- Left for phase 6, as before: the primary button's hover colour (`--accent-hover`, 3.8:1 under white text, the
  guide's value), a run at step 399 of 400 reading "100%", and the label of a greyed-out setting in the light theme
  (4.2:1).
- Not tried: saving a real key, token or notification address (the dialogs were opened and the demo's "When the
  queue ends" was saved, which shows the toast; no dialog's last button was pressed otherwise), a notification
  that is sent, the Downloaded models list with real models, the picture viewer with a run's real pictures (the
  demo's are flat colour squares), a toast that reports a failure, Windows, Firefox, Safari and a real phone or
  touch screen (the 40 px button was measured, not pressed with a finger), and a screen reader.

</details>

## Phase 6: light theme and polish

- Every screen in light, with the acceptance rule; fix what the dark-only work missed.
- Reduced motion, focus order through the rail, screen-reader names for the path, the ring and the drawn controls.
- A pass with a first-time user's eyes over Train Guided from an empty draft to Start: every blocker says what to
  do and links to where.
- Retake every wiki and `docs/screenshots` picture.

The phase is built in four parts, each its own release, like phase 5: (a) the light theme pass, (b) reduced motion,
focus order and screen-reader names, (c) the first-time pass over Train Guided, (d) the pictures, last, so they show
the finished screens.

What the earlier phases left for this one, and the part that takes each: the primary button's hover colour in dark,
a run at step 399 of 400 reading 100% and the label of a greyed-out setting in light are in part a; toasts that
open over the ticket's foot, the ticket's long sentences in the estimates, a recommendation that reads "1 item" and
the Help panel's "wizard" wording are in part c, with the rest of the first-time pass over Train.

Part a (the light theme pass) done in 4.143.0. What was decided while building it:

- **How it was looked at.** Every screen the earlier phases list (about 95: each page, tab, dialog, menu, the
  first-run steps, the viewer) was opened in light at 1280, 1440 and 1920 wide and at 390x844, on the demo server, at
  the 90% page size the app now starts with, and a script read from the drawn page: the contrast of every text, of the
  words in empty fields, of each field's outline against what is around it, of icons, of the chart colours against the
  panel, of text under the pointer, the text sizes, and whether the page scrolls sideways.
  - The dark theme was run the same way after the fixes, because most of them are not light-only.
- **What light got right already.** Nothing scrolled sideways, nothing was cut off, no text was under 14 px and no
  page reported an error at any of the four sizes. The colours come from the guide's light tokens, which were
  chosen for 4.5:1, so plain text passed everywhere.
- **What it missed, and the fix.** (1) The words an empty field shows were the browser's own grey, 3.5:1 on a light
  panel: `::placeholder` is now `--faint` at full opacity.
  - (2) A field's outline was `--border`, 1.3 to 1.5:1 in light and 1.4:1 in dark, though phase 0 had said inputs take
    `--border-strong`: `.rz-input`, `.rz-select`, the caption box and the search boxes now do (3:1 on a panel, a
    raised panel and the page), and the search box on the rail, which is darker than a panel in light, mixes 15% of
    the text colour in to stay at 3:1.
  - This is the one change a dark-theme user sees straight away: fields have a clearer edge.
  - (3) A greyed primary button was the red at 45%, white on pale pink at 1.7:1 in light: it now uses the guide's
    `--accent-disabled-bg` and `--accent-disabled-fg`, which the guide had and the app did not use.
  - (4) A greyed menu entry was dimmed whole, so the line under it that says why it is off was at 1.9:1: the name and
    icon dim, the note does not. (5) The label of a setting that does not apply now was 4.2:1 at 55%: 60% keeps it at
    4.5:1.
  - (6) A link with the hover fill behind it (*More settings*, a recipe's *More*) was 4.4:1: it turns to
    `--accent-text` while the pointer is on it.
  - (7) In dark the primary button under the pointer used the guide's `--accent-hover`, which is brighter there, and
    white on it is 3.8:1: in dark it darkens instead.
- **No guide token was changed.** Every fix is in the app's own sheets and uses tokens the guide already has, so
  no other app is touched. `lightPass.test.ts` reads `tokens.json` and the rules and does the sums for both
  themes, so a later change to either is caught.
- **Left as they are, on purpose.** The chart colours: four of the six are under 3:1 against a light panel, which is
  the usual price of a palette whose colours stay apart for colour-blind readers; the palette passes every hard check
  of the palette validator, and every chart names its lines in a legend, a tooltip or a label, so a line is never told
  by colour alone.
  - Greyed secondary and ghost buttons stay at the guide's 45% (a greyed control is outside the 4.5:1 rule; the
    primary one was fixed because white on pale pink read as broken, not as off).
  - The goal cards on Guided and the look tiles of the first-run dialog keep their faint edge: they are told by their
    picture and their tint, not by an outline.
- **Left from phase 5 and put right.** A run at step 399 of 400 read 100% on the rail's ring and in its spoken
  name, on the run page's band, in the Runs list and on an instance's card, because the share was rounded:
  `wholePercent` in `format.ts` says 100 only when the whole is reached. The rule is for a run's own percent; a
  send, a dataset job, a scoring and a setup stage round as before.
- **Not tried.** Firefox, Safari, Windows, a real phone, a screen reader (part b), forced colours / Windows high
  contrast, and a monitor in daylight: the numbers are the computed colours of the drawn page in Chromium, not
  what a given screen shows.

Part b (reduced motion, focus order, screen-reader names) done in 4.144.0. What was decided while building it:

- **How it was looked at.** An accessibility checker (axe) was run on every screen of the sweep (about 100) at
  1440x900 and 390x844 with "reduce motion" on, for names, roles and states (its contrast rule was left to part a's
  script), and a second script listed everything that still had an animation or a transition. The Tab key was
  walked through the rail and seven pages, and the rail, Guided and All settings were read as the tree a screen
  reader gets.
- **The focus ring had been one pixel thick since 4.142.0.** A browser draws an outline in whole screen pixels and
  rounds down, so the 2 px ring was 1.8, drawn as 1, at the 90% page size the app now starts with (and at every size
  under 100).
  - The ring's width is now a variable set with the page size (`--rz-ring`, `ringWidth` in `zoom.ts`), a hair over two
    screen pixels, and every ring in the app's sheets takes it. Measured after: two screen pixels at 100, 90, 75 and
    50%.
- **The rail is eleven Tab stops before the page.** A link, *Skip to the page*, is now the first stop; it is drawn
  only while it has the focus and puts the focus on the page. Moving the focus by itself on every page change was
  not done: it changes what the keyboard does today and what the tests of every page expect. On a phone the order
  is the top bar, the page, then the places in the bottom bar, as they are drawn; that was left.
- **Reduce motion.** Three busy marks already stopped. Now one rule stops every animation and transition, the
  guide's own button and bar transitions included, without a change to the guide's file. A busy ring is a still
  quarter ring and a busy bar a still striped bar, each beside its words ("Loading the model"), so it still reads
  as busy. The charts never animated.
- **What the checker found, and the fix.** A page with no heading on a phone (Runs and Compare hid their `h1`: it is
  clipped now, not removed).
  - A table or summary that scrolls by itself and could not be reached by keyboard (`ScrollBox`: a Tab stop only while
    it holds more than fits, so a desktop gets no extra stop, and named after its table, so two on a page are told
    apart).
  - The words of an empty search inside the list box (they are beside it now, and the field says the list is closed).
    List items under a list that had the role of a radio group (the group is around the list).
  - A `dl` that held paragraphs (the small line under a number is a second `dd`). Headings that skipped a level on
    Guided and in a dataset's Check (a card is `h2`, a group in it `h3`). An `aside` with the role of a dialog (a
    `section`).
  - Two empty column heads (named for a screen reader). A picture's button whose name left out the score or the word
    printed on it.
- **Left, with the reason.** The running card on the rail: the checker wants the visible words to be one unbroken
  part of the link's name, and the name is "Runs. Idle. No run yet", with the place first and a stop between the
  parts. Every visible word is in the name, in order; the stops are how it is read out, and a test pins the string.
  The *More* button under a long hint keeps its one word: the hint it opens is already read in full.
- **Read and found good:** the path of steps (each step's number, name, value and "Needs attention"), the ring
  (inside a link that carries the whole state as its name), the switches (role `switch` with the setting's name),
  the option cards (role `radio` in a named group) and the steppers.
- **Not tried:** a screen reader itself (NVDA, JAWS, VoiceOver, TalkBack): the tree and the checker say what one
  is given, not how it sounds. Windows high contrast, Firefox, Safari, a real phone, and voice control.

Part c (the first-time pass over Train Guided) done in 4.145.0. What was decided while building it:

- **How it was looked at.** A fresh draft on the demo server was walked from the goal to Start at 1440x900 and
  390x844, reading every line a newcomer meets, and each card's labels were listed from the drawn page. The causes
  that cannot be made on a demo (a run going, a missing model file, a dataset with no pictures) were shown by
  answering the summary's request in the browser with made-up issues; nothing was sent.
- **What the walk found.** With no dataset the ticket listed three errors that are one fact, in the classic UI's
  words: "Dataset folder not found: (none picked)", "pick at least one (datasets), or set dataset_dir" and "(Photos
  page), or create one on the Dataset tab". None had a link, and the foot over Start printed the first. Ticking one
  dataset is all that stood between a fresh draft and Start.
- **The page's own line for a cause it knows, the server's words under it** (`web/src/blockers.ts`).
  - The server's texts are not changed: the classic UI prints them, the trainer raises some, and the Fleet matches one
    by its words. The page keeps a table of the ones it knows: a pattern, where the fix is, and for three of them its
    own line.
  - Issues of one rule that has a line are folded into one row (three no-dataset checks, the two "already running"
    ones), with the gravest level and everything they stop; the texts as they came are under *What the check said*.
  - An issue the table does not know is printed as it came, with no link. A test reads the Python sources and fails
    when a piece of text a rule matches is no longer in them, so a reworded check cannot quietly lose its link.
- **Where a link goes.** A part of the run: the step's card in Guided (the focus goes to the card), the section in All
  settings.
  - A setting Guided does not draw (the reference pictures, a model file, the regularisation folder): All settings at
    that setting, opened and focused, for this visit only; the view the browser remembers stays Guided.
  - Another page: Runs, Datasets, Compare. On a phone the link closes the sheet first, since the page under an open
    sheet cannot take the focus.
- **"A run is going on this PC"** has two endings: "Add this one to the queue, or stop that run first." while Add to
  queue is on, "Start is off until it ends or is stopped." while it is off too, so the line never points at a
  greyed button.
- **Toasts moved, not the ticket.** On a wide page they sit left of the ticket's column, on a phone above the summary
  bar, and at the top while the sheet is open, so none covers Start or the line that says why it is off.
  - Guided is centred once the window is wider than the page, so the rule counts that margin in: a first version that
    did not put a toast 165 px over the ticket at 1920 wide.
  - Measured after at 1240, 1280, 1456, 1920 and 2560 wide and at the 50, 90 and 100% page sizes: 8 to 57 px clear of
    the ticket, in Guided and in All settings.
- **Words.** A recommendation's "Now" is worded by the server as the recommendation is (`now` on an offer: "0.25 MP",
  not "1 item"); short lists read as their values.
  - *Your changes* names a dataset's folder.
  - The picker is named by its own setting ("Datasets", not "Dataset folder"), and a setting whose only visible
    control is not its own takes that control's name ("Model", not "Custom path or HF repo id"; the model list has its
    own hint).
  - The estimates' basis is folded under *How this is worked out*. The reasons of the recommendations and the Extras
    texts no longer name classic pages ("Photos page", "the Wizard"); both UIs show the same new words.
- **The Help panel.** The topic is titled "Guided setup" and its steps are the eight on the path, written from the
  cards as drawn; Getting started and Quick start link to it by that name.
- **Left, with the reason.** The server's refusals keep their classic place names; they are read only by someone
  who opens *What the check said*. The cards' headings ("Goal and model", "Previews and saving") are longer than
  the path's names for the same steps ("Model", "Saving"). The classic UI's own help text was not touched.
- **Not tried:** a person new to the app (the walk was mine), a real run going on the PC, a phone itself.

Part d (the pictures) done after 4.145.0, with no version of its own: only files under `docs/` change, and the
ship rules make no release for that. What was decided while doing it:

- **Which pictures.** The four of the new UI (`docs/screenshots/08` to `11`: the rail beside Runs, Guided, All
  settings, a run's page). They were taken during phases 1 to 4 at the 100% page size; the app has started at 90%
  since 4.142.0, and the pages have changed since. Pictures `01` to `07` are the classic UI, which is still what the
  app opens with and has not changed; they stay until phase 7 makes the new UI the default.
- **How.** Dark, 1440 wide at two device pixels per pixel, the sizes they had (1440x864 for 09, 1440x1080 for 10 and
  11; 08 is 1440x768, a little shorter, so it ends under a whole row), at the page size the app starts with.
  - 08 and 11 are from the repo's mock server (made-up runs, coloured squares for pictures), taken soon after it
    started, so the run that is going is partway (41% and 44%), not at 100% as in the old ones.
  - 09 and 10 are from a demo server with a made-up dataset ticked, so the ticket reads "Ready to start"; 10 shows
    Training > Length and learning rate, as before.
- **The wiki** shows these four by their address on `main` (Getting started), so its pages did not change: they
  show the new pictures once this is merged. The captions still say what is in each picture.
- **Not done:** a light-theme or a phone picture; the classic pictures.

## Phase 7: 5.0.0

**Done (5.0.0, 2026-12-23), on the owner's word.** `/` opens the new UI, the classic UI is at `/classic`. The README, the
wiki's front page and the launcher's catalog lead with the new UI's pictures; `01` to `07` stay as pictures of the classic UI.

The switch-over the feature map already describes (phase 8 there): the new UI becomes the default, the "Try the new
UI" button and "Back to the classic UI" link swap. It happens only after the owner has looked at phases 1 to 6 on
their own machine and said so.

Owed here from phase 6: the pictures of the classic UI (`docs/screenshots/01` to `07`, the README and wiki places
that show them, and the catalog's own under `catalog/rulz-trainer/screenshots`) were left as they are, because the
classic UI is what the app opens with until this phase. They are retaken or replaced with the switch.

## What this plan does not do

- No change to training, the API, the draft, the schema or the classic UI.
- No new settings and no removed settings.
- No new fields for the pictures or the wording in the mock-up; see the open questions for the three places where
  the mock-up showed something the app does not serve.
