# RulZ Pose and Body Match: plan for the nine new features

Written 2026-12-24 against version **0.3.7**. Nothing here is built yet.

## In short

- All nine features ship in **six releases, 0.4.0 to 0.9.0**, each usable on its own. 1.0.0 stays free for "the new
  look is the default" ([new-ui-plan.md](new-ui-plan.md)).
- **No library has to be analysed again.** The database, the scoring rules and the saved analyses do not change.
- With every new option at its default, the ranking stays exactly as it is in 0.3.7. A test holds that: before
  any change, 0.3.7's order, totals, groups and JSON keys for a made-up library are recorded, and every release is
  checked against that record.
- Reference files are still only read. No feature starts the GPU by itself.

| Release | Features | Size | Why here |
| --- | --- | --- | --- |
| **0.4.0** Steer the search | 1 Choose the facing, 2 Body-part focus, 3 Coverage filter | M | Most value; builds the "Search options" row and the filter step the others use |
| **0.5.0** Small helpers | 5 New-files notice, 9 Pose skeleton | M | Independent of the rest |
| **0.6.0** Everyone in the photo | 4 Best person in group photos | M | Changes what a result is (file + person); 6 and 8 need that |
| **0.7.0** Shortlist | 7 Pins, hide, used, save several | M | Selection of several results; 6 and 8 use it |
| **0.8.0** Less repetition | 6 Group near-identical poses | M | Needs the filters, the person and the hidden marks |
| **0.9.0** Batch | 8 Batch matching | M | Uses all of the above |

## Decisions for you

The plan uses the recommended answer unless you say otherwise.

| # | Question | Recommended |
| --- | --- | --- |
| A | Which look gets the features? | **Both.** They sit in the panels both looks share. New look only is less work to check, but the old look is still the default. |
| B | What is on by default? | **Only the new-files notice.** Everything that changes the results starts off. |
| C | A release per step, or all at once? | **Per step**, so you can try each one before the next is built. |
| D | When several results are saved at once (0.7.0, 0.9.0), how is a mirrored match saved? | **Flipped**, so the saved picture has the pose you asked for. A switch turns it off. |
| E | Do pins and hides count in every library? | **Yes**, they belong to the picture. |

## Rules for all six steps

1. `score_pair` and `score_batch` are not touched. Features 1 and 2 change the *input pose* before it is scored.
2. `SCHEMA_VERSION` stays 1: another number makes the app refuse existing databases (`store.py`, `_check_version`).
   New data goes in its own file.
3. Order of work on results: **score → filters (hidden, facing, coverage, minimum score) → best person per picture →
   grouping → Show top N.** The steps after scoring are one plain module with no Qt in it, `library/view.py`, used by the
   window and the batch. It filters *people*, not files, from the start, so 0.6.0 fits in without a rewrite: a
   picture whose second person passes a filter must not vanish because its main person does not.
4. Nothing slow on the UI thread: disk checks, grouping and drawing skeletons run in the background, and an answer to
   an old request is dropped, as the app does today.
5. New choices are saved in `settings.json` with a checked default, and only when they differ from it. An older file
   still loads.
6. The command line keeps its output. New fields on a result (person, box, in-frame marks) stay out of
   `RankResult.to_dict()`, as `file_id` does today.
7. When a filter empties the list, the page says which one and offers **Clear filters**. When it is the
   *Compare* switches that leave too little to compare, the page says that instead.

## 0.4.0: steer the search (1, 2, 3)

**What you see.** A **Search options** row under the sliders:

- **Facing wanted:** Same as input (default), Front, Three-quarter left / right, Profile left / right, Back
  three-quarter left / right, Back. Left and right are the image's.
- **Compare:** Arms, Legs, Head, all on. Turn one off to ignore it. A switch that would leave fewer than
  three limbs of *this input* cannot be turned off, and says why (with a waist-up input, arms have to stay on). It is
  checked again for every new input or person.
- **Show only:** chips with counts for Front, Three-quarter, Profile, Back (Back includes back three-quarter); **Legs in frame**, **Arms in frame**;
  **At least N limbs**.

**How.**

- New `posematch/query_options.py`: `adjust_query(person, facing_yaw, ignored)` returns the person to score.
  - *Facing* turns `joints3d` about the vertical axis by wanted yaw minus the input's yaw. Lean is kept, and the pose
    score does not change, because it is measured against the torso (`scoring.md`, section 12, property 2).
  - *Ignored parts* get confidence 0: elbows and wrists, knees and ankles, or nose, eyes and ears. Shoulders and hips
    stay, so the facing is not affected. The torso twist always counts.
  - A turned pose must not set off the front/back check of RTMW3D-x (its face points are still "clearly visible").
    The two eyes are held just under `FACE_HIGH_CONF`; no limb reads the eyes, so no score changes.
- The window makes the adjusted person **once per change** and keeps it: the fast slider path recognises the query by
  object identity (`rank.py`, `LastComparison`).
- The compare view gets both: the real person to draw, the adjusted one to score. Its facing block says "Wanted:
  profile, toward image right", and an ignored limb says "ignored".
- *Facing chips* use `reference_yaw_deg`, already on every result.
- *In frame* reads the reference's own joints: legs means both hips, knees and ankles inside the picture; arms both
  shoulders, elbows and wrists. The default engine only knows "inside the picture", so a hidden limb still counts as
  in frame. The tooltip says so.

**Done when:** turned by 0, 90, 180 and -90 degrees the pose score is unchanged and the facing is the one asked for;
ignoring a part removes exactly its limbs; a waist-up input never ends in an unexplained empty list; the list and the compare view give the same total; the counts are right; a
slider drag with options on is as fast as before.

## 0.5.0: small helpers (5, 9)

**5, new-files notice.** In the Library panel: "12 new images, 3 changed" with **Analyse** beside it.

- New `library/check.py`, read-only: lists the sources with the existing `list_source` and decides as **Analyse** does
  (`index.py`, `_plan`): a file without a valid analysis for the current engine is new or changed. File names the
  database cannot store are left out, or they would show as new forever. Nothing is written and no model is loaded.
- Runs when a library or engine is chosen, after an analysis, and when the window comes to the front (at most once a minute). Not
  during an analysis. One check at a time, in a thread that cannot keep the app from closing if a drive hangs.
- A folder that is missing or only partly readable is reported as "could not be checked", never as deleted files.

**9, pose skeleton.** **Copy pose skeleton** and **Save pose skeleton** in the right-click menu of a result, and of the
input and the reference in the compare view. (The input side has no menu today; it gets one.)

- New `posematch/skeleton.py`: draws the saved `joints2d` in OpenPose's 18-point body layout on black, at the image's
  size. The neck is the middle of the shoulders. Joints outside the picture are left out. The flipped version uses
  `mirror_person`.
- Saved as `<name>-pose.png`; never overwrites. Only the matched person is drawn.
- Colours and joint order are taken from the published OpenPose/ControlNet drawing code when this is built, not from
  memory, with its licence noted if anything is copied.
- Known limits, said in the help: no hands or face, and hidden limbs are the model's guess.

**Done when:** new, changed, missing and unreadable sources are each reported correctly; the skeleton's joints match
the saved points to the pixel, also flipped. **On your PC:** a ControlNet accepts the skeleton.

## 0.6.0: everyone in the photo (4)

**What you see.** A switch **Check everyone in a photo** (off). A result won by someone other than the main person says
"Person 2 of 3", and its tile outlines them. The compare view opens on that person.

**How.**

- `load_reference_set` loads every saved person. The main people stay first and in today's order, the others follow; a
  list says which file each belongs to. With the switch off only the first part is scored, so results and speed stay
  as they are. The switch becomes part of what the fast slider path checks (`LastComparison`), or toggling it would show
  the old comparison.
- With it on, every person goes through the filters first, then the best total per file wins; equal totals go to the more prominent person. A file is "Not enough body"
  only when nobody in it can be compared. The facing and in-frame values are the winner's.
- People much smaller than the main one are skipped: under a quarter of the main person's box height, a starting value
  to tune on your pictures.
- `ReferenceRow` and `RankedEntry` get the person's number, their box and the image size, which are saved but not loaded
  today. "N scored" keeps counting files, not people.
- A slider can change who wins while the compare view is open. The view then follows the new winner, unless you clicked
  a person there yourself.
- The pose skeleton of 0.5.0 draws the person who won, or the one picked in the compare view.
- The compare view's caption "the list still uses the most prominent person"
  goes when the switch is on.
- Known limit: ComfyUI still gets the whole picture.

**Done when:** off is identical to 0.3.7; on finds a match planted as second person, also with a filter only
that person passes; the list and the open compare view agree after a slider move; toggling the switch changes the result
at once.
Memory and time are measured on a made-up library of 5,000 files with three people each.

## 0.7.0: shortlist (7)

**What you see.** Pin, Hide and Used marks on tiles; chips **Pinned** and **Hidden** (hidden results leave the list and
can be brought back); **Clear used mark**. Ctrl or Shift selects several results, and the right-click menu then offers
**Save N copies**, **Pin** and **Hide** for all of them.

**How.**

- New `library/marks.py` with `marks.json` in the data folder, keyed like the database's files. Written the safe way
  `settings.json` is; it takes a short lock of its own (`marks.lock`) and reads the file again before writing, so two open windows
  do not lose each other's marks. A
  damaged file is set aside, not overwritten.
- *Used* is set when a copy, save or drag has succeeded, not when it starts.
- The marks survive **Clear saved results**. A moved or renamed file loses its marks.
- The grid changes from one to several selected results. Dragging still takes the one tile you grab: how ComfyUI
  handles several files in one drop has not been checked.
- A mirrored result is saved as decision D says; the menu item reads "Save 5 copies (2 flipped)".
- Saving several runs one after the other with one closing note: "8 saved, 1 failed: file is gone".

**Done when:** marks survive a restart, a damaged file and two windows; a failed copy sets no mark; the selection
survives a slider move; double-click, Enter and single drag work as before.

## 0.8.0: group near-identical poses (6)

**What you see.** A switch **Group similar poses** (off) with a Similar slider. A tile shows "+4"; a click lists that
group, with **Back**. **Show top** then counts groups.

**How.**

- New `library/grouping.py`. Going down the list, each result joins the first group whose best result it is close to,
  or starts its own. "Close" means pose *and* facing of the pair are both at or over the limit (95 to start). A
  mirrored match is compared as shown, so a pose and its mirror image can group.
- Each group's best result is compared with all remaining ones in one `compare_batch` call. One `score_pair` call per
  pair would take minutes: measured here, 0.7 ms a pair.
- Runs on a thread of its own, latest request only, after every new ranking and every filter change. The scoring thread
  stays free for the sliders. The list shown stays until the new one is ready, so it does not flicker.
- Pair results are kept per file, person *and* mirrored state on both sides. The mirrored state can change with the
  sliders, so files alone would give wrong groups.
- At most the first 500 results after the filters are grouped, and the summary says so when there are more.

**Done when:** bursts fold into one tile, different poses do not, the best result is always the one shown, and nothing
is lost: groups plus single results equal the plain list. Grouping stays right when a slider flips a result's mirrored
state. The slowest case, 500 different poses, takes under 2 seconds in the background, and a slider move does not wait
for it. **On your PC:** tune the limit on a real library.

## 0.9.0: batch matching (8)

**What you see.** Drop several images on the Input panel, or click **Batch**, to open a Batch window. Choose the top N
(3 to start) and **Start**. Each input gets a row with its best references; click one to leave it out. **Save picks**
copies them to a folder as `<input>__1__<reference>`.

**How.**

- The engine thread gets a batch job beside the library analysis, built like it: stop button, progress, and a normal
  search is answered between images. A batch and a library analysis do not run at the same time, and
  while a batch runs, **Clear saved results**, **Remove library** and changing a library are off, with the reason.
- **Unload**, an engine change and closing the window stop the batch. A model that cannot load or a full card ends it
  with the usual message; it is not noted on every row. Only a bad picture stays on its own row, and five engine errors
  in a row end the batch, as in an analysis.
- The library is loaded once. Every input is ranked with the settings of the moment you press Start, through the same
  filter function as the window, and grouping if it is on.
- The main person of each input is used; a row with several people says so and lets you choose another. An input with no
  person or an unreadable file keeps its row, with the reason.
- Saving reuses the code of 0.7.0 and never overwrites. `save_copy` learns to take a name; long names are shortened.
- Image files only. Video stays out of scope; the Clip Extractor can make frames.

**Done when:** a batch of 1 gives the same results as a normal search; stop, unload, changing the engine and closing the
window during a batch are each safe; Clear and Remove cannot run during it; one bad input does not end the batch.

## How each step is built and checked

1. Fetch the newest `main` and branch from it. The steps run one after the other, because they share `main_window.py`,
   `results.py` and `rank.py`.
2. Inside a step, one agent builds the part without a window, with its tests; when that is checked, another builds the
   screens. Step 0.6.0 is treated as high-risk (it changes the ranking): built at high effort, two separate reviews. The
   others get one.
3. The look follows the RulZ design guide. Where it has no rule (the group badge, the marks on a tile), you are asked
   before one is made up.
4. Every step is looked at in both looks and both themes, at the smallest window (1100 x 700) and the new look's largest
   page size: every new control reachable with Tab, and the results grid still usable.
5. The full test suite runs in the cloud and on Windows in CI. On 2026-12-24 the unchanged code gives 1,129 passed, 17
   skipped, 4 failed on Linux. Those 4 are the baseline to compare with; CI on Windows has to be all green.
6. In the same pull request: version, README, `docs/`, screenshots made with the fake engine, the wiki page and the
   launcher's catalog copy. It is merged and released as `.claude/ship.json` says.
7. You get a short list to try on the PC. The next step starts after your OK.

**Needs from you:** push access to the repository for the session that builds this, and the PC checks. The checks use
your GPU only when you run them, or after you say yes to that one job.

## Risks

| Risk | What the plan does |
| --- | --- |
| The facing angle has never been checked on a photo with a known angle | Check 0.4.0 on a few of your own front, side and back pictures before building on it |
| Too many controls | Everything new sits in one row that folds away, with a mark when an option is on |
| The filters and the ranking disagree between windows | One filter function and one adjusted person for list, compare view and batch |
| `main_window.py` keeps growing | New logic goes in the new modules; the window only connects them |
| "Similar" and "too small" limits are guesses | Each is one named number, tuned on your pictures |

## Not included

Head-direction score, "unsure" marks, cropping a picture to the matched person, dragging several files at once, video
files, talking to ComfyUI directly.
