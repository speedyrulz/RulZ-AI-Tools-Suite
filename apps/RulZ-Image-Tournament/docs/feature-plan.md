# RulZ Image Tournament: plan for two bug fixes and eight features

Written 2026-12-24 against version **1.8.6**. Nothing here is built yet.

## Order and releases

One pull request and one release per row. Each leaves a working app, so you can stop after any of them.

| # | Version | What ships | Size | Depends on |
| --- | --- | --- | --- | --- |
| 1 | 1.8.7 | The two bug fixes | S | - |
| 2 | 1.9.0 | Flip view, blind mode, right-click menu | M | - |
| 3 | 1.10.0 | Decide later, keep both | M | 2 (safe order changes) |
| 4 | 1.11.0 | Match results are recorded; final standings | L | 3 (so "keep both" is recorded from the start) |
| 5 | 1.12.0 | Generation settings | M to L | - |
| 6 | 1.13.0 | Quick first cull | M to L | 2 and 4 (safe order changes, thumbnails) |
| 7 | 1.14.0 | Win tally | M | 4 and 5 |

## Rules for every release

- **No loser's file is handled differently from today**, and nothing new deletes, recycles or moves a file. The only new
  file writes on your pictures' side are copies you ask for (standings).
- **The bracket code and file formats stay readable by older versions.** `tournament.txt` keeps its header and sections.
- **Both looks get every feature.** Keys and drawing live in the shared window. The new look gets proper buttons; the old
  toolbar has no room, so it gets one **More** button with a menu.
- **Nothing new runs in the middle of a pick.** Decide later, keep both, the cull and the blind shuffle follow the same guards
  as a pick: not while a pick or undo is under way, not before the pair is shown, not from a held key or a double-click.
- New logic goes in small files without window code, so the tests can run it. C# 5 only, no packages.
- Every release: tests, README, wiki pages (with the *Recent versions* row), the in-app Help panel, and the version in
  `src/Program.cs` (two lines).

### New keys (all free today)

| Key | Does |
| --- | --- |
| `X` | Switch to Flip view; in Flip view, hold it to see the other image |
| `↓` or `L` | Decide later |
| `↑` or `B` | Keep both |
| `I` | Show or hide generation settings |

`V` and `S` keep switching between Side by side and Split.

---

## 1. Bug fixes (1.8.7)

**1a. Closing the "Resume?" question deletes the saved tournament (new look).**

- `Notice` gets a flag `DismissCancels`. With it, Esc, the X and Alt+F4 in `NewDialog` return *Cancel*, not *No*.
  Only the Resume question sets it.
- `OfferResume` deletes only on an explicit *No* (**Start over**). *Cancel* takes the path "Not now" already takes for
  missing images: the save stays on disk and is offered at the next start.
- Tests: Esc, X and Alt+F4 each leave `tournament.txt` and `picks.txt` as they were; **Start over** still deletes them;
  images added after a dismissal still ask before replacing the save.

**1b. Undo gets stuck when a loser is gone from the Losers folder.**

- When the moved file is really gone, the app asks: *"That image is no
  longer in the Losers folder. Undo the pick without it?"* Yes takes the pick back and leaves the missing image out.
  "Really gone" includes the whole Losers folder having been deleted, as long as the image's original folder can be reached.
- Older undo steps still list that image, so after every later undo the app leaves it out again, but only if its
  file is still missing. An image you put back and added again stays.
- A drive that isn't connected, or a file of the same name in the way, keeps today's message and changes nothing. The
  message stops claiming the image "is still in the Losers folder" when that isn't known.
- Tests: delete the last loser (and, separately, the whole folder), undo twice, both picks come back; the drive-missing case leaves the history alone.

---

## 2. Flip view, blind mode, right-click menu (1.9.0)

**Flip view.** A third view beside Side by side and Split. The left image fills the window; hold `X` and the right one
takes its place at the same zoom and spot; let go and the left is back.

- `CompareView` draws the visible image with the existing `Scene` and keeps a finished picture of **each** side, so the
  swap is instant. That is one more window-sized bitmap, only in this view. The draw-ahead of the next pair prepares its
  left side first.
- A clear LEFT or RIGHT label shows which one you see. The pick keys don't change meaning.
- Key release needs new handling: the app sees only key presses today. Letting go, losing focus, a dialog, or a new pair
  all return to the left image.
- Saved under its own key (`flip`), because the launcher's settings backup knows only the two old values of `viewMode`.
- Tests: hold and release, focus lost while held, new pair while held, images of different sizes, `X` typed in the
  Losers folder box.

**Blind mode.** A checkbox: *Hide names until there is a champion*.

- Hides the file name, pixel size, file size and zoom percentage on the images, the bye's name in both looks, and the
  error text of an image that can't be opened. The champion and the standings show everything.
- Newly added images are always shuffled while it is on, so order can't give them away. Turning it on before the first
  pick also shuffles what is already loaded, and clears earlier undo steps so an undo can't bring the old order back. After
  the first pick, the order stays.
- That shuffle is the first **safe order change** (next paragraph).
- Error messages about a file that can't be moved still name it, because you need that to fix it.

**Safe order changes** (used by the blind shuffle, decide later, keep both and the cull). After a crash the app replays picks
from `picks.txt`, matching each to the saved pair. If the order had changed without being saved, no later pick would match,
and those losers would be reported missing. So an order change is **saved to disk first and takes effect only then**. If the
save fails, nothing changes and the app says so. Undoing an order change works the same way. While an older save is being
held for later there is nothing to replay, so the change simply applies.

- Tests: a crash straight after the change and one pick later; a save that fails; each action tried during a slow pick.

**Right-click menu** on either image and on the champion: *Show in Explorer*, *Copy path*, *Copy image*.

- Acts on the image under the cursor. Off while a pick is being carried out, and in blind mode until the champion.
- *Copy image* works on its own copy of the pixels, because a worker thread may be drawing from the original. A busy
  clipboard gives a short notice, not a crash.

---

## 3. Decide later, keep both (1.10.0)

- **Decide later** moves the pair to the end of the round, before an odd image waiting for its bye, so nobody else's
  pairing shifts. Off when it is the round's last match.
- **Keep both** sends both images to the next round. Off in the final (two images left), where it could never end.
- Neither counts as a decided match, so "12 of 63 matches decided" still adds up: that number is really the count of
  images knocked out.
- Both can be undone, and touch no files. They build new lists rather than changing the current ones, because undo
  steps share them (`Tournament.cs:11`).
- Both are safe order changes, as described in release 2.
- An undo step without a loser is new: today's undo code would crash on it, also in its shutdown path. Both get handled.
- Tests: odd and even rounds, with a bye, last match, three images left, undo of each, save and load, undo through the
  window as well as in the bracket, a round where every pair is kept.

---

## 4. Match results and final standings (1.11.0)

**The record.** `Tournament` keeps a list of results: the pair, who won or that both stayed, the round, and where the loser
went. It is written inside the bracket code itself, so picks replayed after a crash are recorded too. Undo steps store
only the list's length, like the lists they already share.

**Saving it** without breaking older versions:

- Results go to a file of their own. An unknown section in `tournament.txt` would be read as image paths by older
  versions, so it can't go there.
- Each save writes a new `results-<number>.txt`, and `tournament.txt` gets one extra header number naming it. Older versions
  skip unknown headers, but only whole numbers up to 2,147,483,647, so the number is kept in that range.
- Old results files are deleted only **after** `tournament.txt` has been replaced. A crash, or several failed saves in a row,
  therefore always leaves the file the saved tournament refers to. They go when the saved tournament goes.
- If the file is missing (an older version played in between, or the tournament was saved before 1.11.0), standings say
  *"Earlier matches weren't recorded"* and go on from there.

**The standings window**, opened by a **Standings** button on the champion screen:

- Champion, runner-up, then groups such as *Last 4*, *Last 8*, *Last 16*, with thumbnails. Images inside a group went out in
  the same round and are **tied**, and the window says so: a knockout doesn't rank them.
- The number is simply how many images got at least that far, so it can be *Last 3* or *Last 6*. "Semifinalists" and
  "quarterfinalists" would be wrong as soon as there are byes, "keep both" or late additions.
- An image that lost and was added again counts once, by its last result, also when it was added from the Losers folder
  under its new path.
- **Copy to a folder**: choose how far down, by group; the number of images is shown. Copies are
  named `01 champion - name.png`, `02 runner-up - …`; an existing file is never overwritten. Runs off the window's
  thread with progress and Cancel, and lists what couldn't be copied.
- **Recycled or deleted losers** are listed but can't be copied. A loser whose crash-recovered location isn't known is
  marked so; the app doesn't guess, since the same name may belong to another image.
- **Save as CSV**.
- Thumbnails come from a small shared loader (also used by the cull) that decodes only what is on screen.
- Tests: groups for 2 to 17 images, byes, keep both, undo, champion challenged by added images, a crash between the two
  files, several failed saves in a row, a loser added again, an older-version file, copy with name clashes and missing files.

---

## 5. Generation settings (1.12.0)

`I` or a checkbox shows a box at the bottom of each image: model, LoRAs with strengths, seed, steps, CFG, sampler,
scheduler and prompt. **Lines that differ between the two are highlighted**; for prompts, the first differing part shows.

- New `GenerationInfo.cs` reads PNG text blocks from the bytes the app already has in memory, so no extra disk reads.
  It is separate from the image decoding check, and any failure there only means "no settings": the picture always opens.
- **A1111 and Forge**: the `parameters` text.
- **ComfyUI**: the `prompt` block. It follows the links back from the saved image to the sampler, then to the model, LoRA
  and text nodes. Where a custom node isn't known, it falls back to input names such as `lora_name`, `unet_name`,
  `seed` and `steps`. Several samplers or seeds: the one feeding the saved image comes first.
- Known traps: ComfyUI can write `NaN`, which strict JSON readers refuse; huge workflows (size and depth limits, then
  "too large to read"); loops in the links.
- `build.ps1` needs `System.Web.Extensions` in the two app builds. It ships with Windows; only the tests use it
  now. The suite's screenshot script (`tools/screenshots/build_tournament_copy.ps1`) compiles the same files and needs the same
  one-line change, the only edit outside this app apart from its wiki pages.
- PNG only at first. JPEG and WebP say nothing rather than something wrong. Hidden in blind mode.
- **Needed from you:** three to five PNGs from your own workflows (with your LoRA stack), as test cases. Without them I'd
  build against standard nodes and yours may show blanks. Use throwaway prompts: the repo is public, and I'd strip
  the pictures down to their settings.

---

## 6. Quick first cull (1.13.0)

A **Quick cull** button, offered only before the first pick: a thumbnail grid where you click the obvious rejects.

- Click or Space marks an image, Shift+click marks a range, and a counter shows *"37 out, 163 stay"*. A bigger preview shows for the
  image under the cursor. In blind mode the names stay hidden.
- **Rejects only leave the tournament. Their files stay where they are**, whatever the loser setting says, and the button
  says so. At least two images must stay.
- One Ctrl+Z brings them all back (one undo step, no files to move).
- Images sent to the app while the window is open wait until it closes. The button is off while a folder is still being
  searched; otherwise that search could add the rejects back.
- The grid draws only what is visible and decodes through the same two-at-a-time limit, so 2,000 images don't fill memory.
- Standings count them as *"37 removed in the cull"*, not as losers.
- Moving rejects to the Losers folder can be added later. It handles many files in one go, with partial failures and undo, so
  it deserves its own release.

---

## 7. Win tally (1.14.0)

A second tab in the standings window: wins per **folder**, **LoRA**, **model** or **sampler**.

- Release 4 stores the pair of every match. This one also stores each image's short settings at the time of the match, so
  recycled and deleted losers still count. Matches played before 1.14.0, and the
  rare pick replayed after a crash whose loser is gone, count by folder only.
- Folder means where the image was before the tournament moved it.
- A match between two images of the same group isn't counted: it says nothing about the group. An image with several LoRAs
  counts for each one the other image doesn't have.
- Shows wins, matches and win rate, and marks groups with fewer than 10 matches as *too few to tell*. A knockout shows
  strong images more often, so the window says this is a hint, not a test.
- Decide later and keep both don't count.

---

## How it gets checked

- **Tests on every pull request.** GitHub builds the app on Windows and runs its bracket and window tests
  (`build.ps1 -Test`). Every item above adds cases. A red run is never merged.
- **Independent review.** Releases 1 to 4 touch undo, saving or crash recovery, so two separate reviewers check
  each of them; the others get one. All reviewers here are Claude. A Codex review on your PC is worth doing for 3 and 4.
- **On your PC, after each release** (this cloud session can't run the app): both looks, both themes, 100% and 150%
  scaling; how instant Flip feels at 4K; copy image into another program; settings from your own ComfyUI pictures.

## Shipping

The suite's own rules say to merge and release each finished version once its checks are green, so these would ship one by
one without asking again. This session can only read the repo so far; it needs push access before release 1.

## Left out on purpose

Reject both, four images per match, Elo or Swiss rating, sending several images to Image Preparer, and look-alike seeding.
The new options (blind, flip, settings box) also won't be in the launcher's settings backup, since that is the launcher's
code and outside this app.

## Your decisions

1. **Old look:** add everything there too, through one **More** button (planned), or only in the new look, since the old
   one is due to be removed?
2. **Standings after closing:** a decided tournament is forgotten when you close the app. Keep it that way (planned; copy
   or CSV first), or keep the last standings so you can reopen them?
3. **Sample PNGs** for release 5: can you supply a few?
