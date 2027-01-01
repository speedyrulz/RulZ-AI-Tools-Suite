# Using the Grid

![Editing a caption in the grid](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/Rulz-Training-Captioner/docs/screenshots/04-edit-caption.png)

## Adding images

Add images or folders (with or without subfolders) from the File menu or by dragging them in.

<details>
<summary>More details</summary>

| Action | How |
| --- | --- |
| Add individual images | **Add images…** (`Ctrl+O`) |
| Add a folder | **Add folder…** (`Ctrl+Shift+O`): images directly inside the folder |
| Add a folder and its subfolders | **File ▸ Add folder (with subfolders)…** |
| Drag and drop | Drop files or folders on the window. **Folders dropped this way include their subfolders.** |

Supported formats: JPG, JPEG, PNG, WebP, BMP, GIF, TIF, TIFF. Images already in the list are not added twice. Each batch you add is sorted folder by folder, then in natural order (`img2` before `img10`), so images from different subfolders don't get mixed together.

Folders are read in the background (since 1.4.0): the status bar counts the images as they are read, and you can keep working meanwhile. A folder that can't be opened (no permission, a disconnected drive) is skipped and named in **View ▸ Log**; the rest is still added. **Clear list** also cancels a folder that is still being read.

If images you add share a name with different extensions (`photo.png` and `photo.jpg`), the app warns you: they would share one caption file, `photo.txt`. Rename or remove one of each pair.

Removing images from the list never deletes files on disk. Images you remove (or clear) while a run is going are skipped by it (since 1.5.0), instead of being captioned for nothing.

A caption file that is there but can't be read (another program has it locked, no permission) is named in **View ▸ Log** and its card is red. *Caption all* with *Skip images that already have a caption* leaves it out, and it is never replaced by a caption you haven't seen: if you type in its box later, the app reads the file again first and shows its caption if it can.

</details>

## Video clips (2.0.0)

Video clips (`.mp4 .mov .webm .mkv .avi .m4v`, the types RulZ Trainer reads) are added like images and get a caption file with the same name: `clip.mp4` gets `clip.txt`, which is what RulZ Trainer reads for that clip.

<details>
<summary>More details</summary>

- **Needs ffmpeg and ffprobe on PATH** (for example `winget install Gyan.FFmpeg`, then restart the app). Without them clips are still listed, with a plain "no preview" card, and captioning a clip fails with a message saying so; images are still captioned.
- **What the model sees:** captioning models read pictures, so the app cuts evenly spaced still frames from the clip and sends them in time order, **in one request**. **Settings ▸ Video clips** sets the number of frames (1-8, default 4) and their size (long side, default 768 px, never above *Resize longest image side to*). A model that reads only one picture per request needs *Frames per clip* = 1; the error message says so.
- **Video prompt:** clips use the video system prompt and user message from **Settings ▸ Video clips**, instead of the main prompt and any folder prompt. The caption prefix, suffix and trigger word (also a folder's own) still apply, and `{folder}` `{filename}` `{trigger}` work in the video prompt.
- **Grid:** a clip's thumbnail is its middle frame, with a red **clip** mark. The status bar counts clips: "5 files (4 clips)".
- **Large preview** (Space): shows the frames the model gets, no playback.
- **Export dataset** copies clips and their captions. **Compare prompts** and **Caption on vast.ai** leave clips out and say how many.
- A clip and an image with the same name in one folder (`clip.mp4` and `clip.jpg`) would share `clip.txt`; the app warns, as it does for images.

</details>

## Each card

- **Thumbnail** with a coloured status dot (see below)
- **File name**, and when the [caption check](#needs-review-caption-check) found something, an amber **!** on the thumbnail and a short reason (*cut off*, *chat text*…) at the right of the name. Hover the card for the whole reason.
- **Caption box**: the contents of the matching `.txt` file

### Status dots

| Colour | Meaning |
| --- | --- |
| Green | Has a caption |
| Amber | No caption yet |
| Purple | Queued for captioning |
| Blue | Being captioned right now (before 1.4.0 this dot never appeared) |
| Red | Captioning failed, the caption couldn't be saved, or the caption file couldn't be read (see **View ▸ Log**) |

## Editing captions

Click inside a caption box, type, and click anywhere else; the `.txt` file is written right then.

<details>
<summary>More details</summary>

1. **Click inside the caption box** of a card. It turns into a text editor.
2. Type, delete or paste.
3. **Click anywhere else** to finish. The `.txt` file is written at that moment.

Rules:

- If the image has **no `.txt` yet**, one is **created** as soon as you add text.
- Removing text **updates** the file. If you delete everything, an empty `.txt` is left in place (some trainers need the file to exist).
- Clicking into a box and leaving without typing does **not** create or change the file (before 1.5.0, a file with Windows line endings or a trailing new line was rewritten, and during a run the model's new caption was then thrown away as if you had edited it).
- What you type stays put while the card updates (its thumbnail finishing, its status dot changing). Before 1.5.0 those updates could erase it.
- Pressing **Caption all** or **Caption selected** while a box is open saves what you typed first, so *skip existing* counts it as a caption.
- `Esc` while editing cancels the change.
- If you edit a caption while its image is waiting for or being captioned, your edit wins: the model's caption is not saved, and the log shows it (*Kept your edit of …*).
- `Enter` starts a new line inside the caption. The *single line* option in Settings only applies to captions the model generates.
- Files are saved as UTF-8. Existing captions that aren't UTF-8 are read as Windows-1252 (the usual Windows encoding for Western languages), so older files load without odd characters. Notepad's "Unicode" files (UTF-16) are read too, since 1.5.0.
- A caption is saved as a new file that then replaces the old one (since 1.5.0), so a full disk, a dropped network drive or a crash while saving leaves the old caption as it was. If another program keeps the file open, it is written in place instead, as before.

Edits are made directly in your dataset folder, so there is no separate "save" step and nothing is lost if the app closes.

</details>

## Selecting

- Click a card to select it. `Ctrl`+click and `Shift`+click select several.
- **Caption selected** (`Ctrl+Shift+Enter`) captions the selection and **overwrites** existing captions.
- **Remove selected** (`Del`) takes them out of the list (files stay on disk).

## Large preview (1.12.0)

Press `Space` on the grid, or double-click a thumbnail (not the caption box), to open the image at full size
next to its caption. **View ▸ Preview** and the right-click menu open it too. The window stays open while
captioning runs.

- `Page Down` / `Page Up`: next / previous image, in the order and filter the grid shows. `Right` / `Left` do the
  same when the caption box is not selected.
- `Ctrl+Enter`: save and go to the next image. `Tab`: switch between the image and the caption box. `Esc`: close.
- **Zoom** (since 2.10.0): the mouse wheel zooms in and out, dragging moves the image, a double-click switches between
  the whole image and 100%. `Ctrl+0` shows the whole image, `Ctrl` with `+` or `-` zooms. The zoom stays when you go to
  the next image. It works in **Review changes** too.
- With a [length limit](#needs-review-caption-check) set, a line under the caption shows its estimated length.
- Only text you type is saved, when you move on or close, the same way as in a card's caption box (undo and the
  caption check included). A caption that arrives from a run while you type does not replace your text; what
  you typed counts as your edit.
- If a caption file can't be written, the window stays on that image with your text. Closing again asks before
  the text is dropped.
- Since 2.8.4, quitting the app, clearing the list or removing an image also tries to save such text again, and asks
  before it is dropped.

## Tags and words (1.12.0)

**View ▸ Tags and words** opens a panel on the right with every tag in the captions and how many captions use
it, with their share. Use it to spot a misspelled trigger word, a tag in nearly every caption, or rare junk.

- **Tags (comma separated)** counts the parts between commas (also semicolons and line breaks), ignoring case,
  extra spaces and a closing period. **Words** counts single words; **Hide common words** leaves out words such
  as *a*, *the*, *and*.
- The counts cover every image in the list, not just the shown ones. Each caption counts once per term.
- Click a term to show only the images that have it (together with **Show** and **Search**); **Clear** shows all
  again.
- **Rename…** and **Delete…** change the selected term in every caption after a preview, as one undo step. A
  rename that makes a tag appear twice in a caption keeps it once. A caption that would become empty is left
  alone. Captions a running job changes while the confirm dialog is open are left as they are, and the app says
  how many.

## Right-click menu

- **Preview**: the [large preview](#large-preview-1120) of this image
- **Caption selected**
- **Compare prompts…**: try 2-3 prompts on 1-4 selected images side by side (see [Prompts](Training-Captioner-Prompts#compare-prompts-1130))
- **Export selected…**: copy the selected images and captions into a new dataset folder (see [Export dataset](#export-dataset-1140))
- **Clear captions**: empties the caption of every selected image (asks first)
- **Mark as checked** and **Remove checked mark**: see [Reviewing a dataset](#reviewing-a-dataset-2110)
- **Show in Explorer**: opens the folder with the image highlighted
- **Remove from list**

## Finding things

The toolbar has:

- **Show**: *All*, *Missing captions*, *Captioned*, *Needs review*, *Failed*, *Not checked* (since 2.11.0)
- With *Needs review* on, a box next to it picks one problem, such as *cut off* (since 2.11.0)
- **Sort** (since 2.11.0): as added, folder and name, caption length, or problem. Cards stay where they are while you type or a run goes on, and new images go to the end; **Sort again** sorts them as they are now. **Caption all** and the large preview follow the order shown
- **Search**: filters by file name **or** caption text once you pause typing (pressing *Caption all* right away still uses what you typed)
- **Thumbnails** slider: card size from small to large

**Caption all** works on what is currently **shown**. Filter to *Missing captions* first if you only want to fill gaps (or just leave *Skip images that already have a caption* ticked).

**Revise existing captions** (since 2.6.0) corrects the captions you have instead of writing new ones. Use it when the old captions name things the model can't tell apart by itself.

<details>
<summary>How revising works</summary>

- The model is shown each image's caption as well as the image: what is wrong for the image is changed, and what is right stays in the same words, names and style words included.
- The caption prefix and suffix are taken off first and put back on the reply. A trigger word in the prefix or suffix goes with them; any other stays in the caption, and the model is told to keep it.
- An image with no caption yet is captioned from scratch.
- While it is ticked, *Caption all* takes every image shown (*Skip* is greyed out), except a caption file that couldn't be read.
- It works the same with **Caption on vast.ai**, and **Undo** brings the old captions back.

</details>

While captions come in, the status bar (new look: next to the title, and **Activity**) also shows the speed and the time
left, such as "12 a minute, about 38 min left" (since 2.10.0). It appears after a few captions, and on vast.ai too.

The status bar shows totals: images, captioned and missing, how many are flagged to review, and how many the grid shows when a filter or search hides some.

## Reviewing a dataset (2.11.0)

Mark the captions you have looked at, stop, and go on another day.

- **Mark as checked** (`Ctrl+M`) marks the selected captions; `Ctrl+Shift+M` removes the mark. Both are in the **Edit** menu
  and the right-click menu. A marked card shows a small tick.
- In the [large preview](#large-preview-1120), `Ctrl+Shift+Enter` or **Checked, next** saves what you typed, marks the
  caption and goes to the next image. With **Show ▸ Not checked** on, you see only what is left.
- The totals show how far you are, such as "120 of 500 checked".
- A mark belongs to that exact caption: change the caption and the mark goes. It hides only the problems that showed when
  you set it, so a word you ban later still shows up.
- Marks survive a restart. They are kept in the app's settings folder, by file path, not in your dataset folders: moving
  or renaming a folder loses them, and marks a year old are removed.
- **Export dataset** can **Leave out images not checked**.

## Needs review (caption check)

Every caption is checked for signs that the model got it wrong, and those are marked for review.

<details>
<summary>More details</summary>

Since 1.6.0 every caption is checked for signs that the model got it wrong. The check reads the text only
(no model), so it is quick even on 20,000 captions, and it can be wrong. It looks for:

| Check | Card shows | Example |
| --- | --- | --- |
| Cut off | *cut off* | Stopped by *Max new tokens*, or ends in the middle of a sentence |
| Refusal | *refusal* | "I'm sorry, I can't…" |
| Chat text | *chat text* | "Sure, here is…", "Let me know if…" |
| About the image | *about the image* | "This image shows…" ("A photo of…" is fine) |
| Markup | *markup* | Markdown, lists, or leftover model tokens |
| Repeats | *repeats* | A phrase or tag repeated over and over |
| Length | *length* | Much shorter or longer than the other captions (needs 8 or more captions to compare) |
| Duplicate | *duplicate* | The same caption as another image (captions of 5 words or more) |
| Flagged word | *flagged word* | One of the words you list in Settings |
| Missing word | *missing word* | Lacks one of your **Required words** (since 1.11.0) |
| Banned word | *banned word* | Has one of your **Banned words** (since 1.11.0) |
| Too long | *too long* | Longer than the model you train can read (since 2.10.0). Off until you set **Training for** in Settings |

- **Show ▸ Needs review** lists the flagged images, plus the ones whose captioning failed.
- Your caption prefix and suffix are left out when the check looks at how a caption starts and ends, so a
  trigger word in front doesn't hide a refusal behind it.
- **Captions ▸ Re-caption flagged** (since 1.11.0) captions again just the marked images the grid shows (not the
  ones marked as checked). A small window picks the prompt (the current one or a saved one) and *Max new
  tokens* for that run only; your settings stay as they are. The run is one undo step.
- **Too long** counts tokens by an estimate, usually within about 10%, so look at captions close to the limit yourself.
  The trigger word is counted when the caption lacks it, because RulZ Trainer adds it. Some trainers can use longer
  captions with SDXL; pick **Custom** then. A caption that is only too long is still exported, and **Re-caption
  flagged** takes it only when you tick that box.
- A caption that is fine after all: select it and use **Edit ▸ Mark as checked**. The mark stays away
  until the caption changes (before 2.11.0 also until the app closed).
- Each check can be switched off in [Settings ▸ Caption check](Training-Captioner-Settings-Reference#caption-check-tab).
- A card whose caption box is open stays in the list while you type, even if the filter would drop it now.

</details>

## Editing many captions at once

Find and replace, or add text to the start or end, across many captions at once.

<details>
<summary>More details</summary>

**Edit ▸ Find and replace** (`Ctrl+H`) and **Edit ▸ Add text to captions** open one dialog:

- **Action**: find and replace, add to the start, or add to the end.
- **Find** / **Replace with**: leave *Replace with* empty to remove what is found. Options: *Match case*,
  *Whole words* ("cat" in "a cat sits", not in "category"), *Regular expression* (Python syntax; the
  replacement may use `\1`, `\2`… for groups). An image without a caption never gets one this way (since 2.8.4).
- **Apply to**: the selected images, or all images the grid shows (so a filter or search narrows it).
- Before you press **Apply** the dialog says how many matches and captions would change.
- Adding text skips empty captions and ones that already start (or end) with it, whatever its case or spacing.
- The dialog stays open for the next edit. Each **Apply** is one undo step.

**Edit ▸ Remove banned words** (since 1.11.0) takes your **Banned words** out of the selected images or all images
the grid shows. It lists each caption before and after, and changes nothing until you press **Remove**. Only the
words go (whole words, any case), plus the commas and spaces left around them; the grammar is not repaired. A
caption that would be left empty is skipped. If captions change while the window is open, **Remove** first shows
the new list. Each **Remove** is one undo step.

</details>

## Export dataset (1.14.0)

**File ▸ Export dataset…** (or **Export selected…** in the right-click menu) copies the images and their captions
into a **new dataset folder**, ready for training. Your original images and caption files are only read, never
moved or changed.

<details>
<summary>Step by step</summary>

1. **Dataset name** and **In folder**: by default the new folder goes in RulZ Trainer's datasets folder, so it
   shows up in the Trainer's dataset list. The name takes up to 64 letters, digits, spaces and `- _ .`; a folder you
   type needs its full path. **Trainer datasets** switches back to it, **Browse…** picks any other
   folder. The Captioner finds RulZ Trainer next to itself in the suite; if it can't, **Find RulZ Trainer…** lets
   you point to it once.
2. **All … listed images** or **Only the … selected images** (the app fills in the numbers). Images without a caption are always left out. Tick **Leave out
   flagged images** to also leave out the ones the [caption check](#needs-review-caption-check) flags. **Leave out
   images not checked** (since 2.11.0) keeps only captions you marked as checked.

   **Leave the trigger word out** (since 2.10.0, off by default): RulZ Trainer puts the trigger word in front of every
   caption itself, so a caption that already starts with "ohwx," would have it twice. Ticked, the exported copies leave
   it out; your own captions stay as they are. It needs one trigger word for all exported images. Leave it off for
   trainers that don't add the word.
3. **Repeats** per folder: each source folder keeps its name in the dataset; a count above 1 exports it as `N_name` (for
   example `10_anna`). RulZ Trainer reads these names only when its **Folder repeats** setting is on (off by default);
   Kohya and OneTrainer read the same names.

   A subfolder set to 1 inside a repeated folder is exported as `1_name`, so it is not repeated too. A folder whose own
   name starts with a number (`5_anna`) counts as that many repeats, and the window says so. A year or a date is part of
   the name: `2024_trip` is exported as `1_2024_trip` when another folder has a repeat count (since 2.8.4).
4. **Also write metadata.jsonl** (off by default) adds one line per image (`file_name`, `text`) for trainers that
   use that format. RulZ Trainer doesn't need it: it reads the `.txt` next to each image.
5. **Export**. The copy goes into a temporary `<name>.rulz-partial` folder that is renamed when everything is
   copied; **Cancel** or an error removes only that folder. Export checks the free space first and refuses a
   folder inside one of the folders the images come from.

The captions exported are the ones the list shows at that moment, also while captioning is running.

</details>

## Undo and redo

**Edit ▸ Undo** (`Ctrl+Z`) and **Edit ▸ Redo** (`Ctrl+Y`) take back caption changes made in the app: typing in a
box, bulk edits, clearing captions, and the captions a captioning run wrote (the whole run is one step). The
menu names the step and how many captions it holds.

- The last 30 steps are kept (at most 200,000 captions in all).
- A caption file another program changed since is left alone; the status bar says how many were.
- A caption with typed text that couldn't be saved yet is left alone too, so that text isn't lost. The same goes for bulk edits.
- Undo and redo are off while captioning runs.
- Undo forgets everything when the app closes or the list is cleared. Restore points (below) don't.

## Check against image (2.14.0)

The caption check above only reads text. **Captions ▸ Check against image…** (new look: **Edit** menu, or right-click)
shows each image and its caption to your vision model and asks which details don't match.

- Choose the selected images, the ones shown, or those you haven't marked as checked. Captions already checked are skipped.
- **It never changes a caption.** It makes no undo step and no restore point.
- A caption with a doubtful detail goes to **Needs review** as "doesn't match". The preview (`Space`) underlines the
  details and says what the model sees instead. What the caption leaves out is listed too, but doesn't flag it.
- **The model can be wrong.** Look before you change anything. **Mark as checked** takes a caption off the list; only
  different details bring it back.
- An answer that can't be read counts as "not checked", never as fine.
- Changing a caption drops its result. Results are kept when you close the app.
- **Re-caption flagged** leaves these images out unless you tick their own box.
- It uses your local or external server, about one request per image. It doesn't run on vast.ai.

## Restore points and run review (2.9.0)

Before a captioning run or a bulk change writes a caption file, its old text is saved to disk. This covers local and
vast.ai runs, captions recovered from vast.ai, find and replace, adding text, renaming or deleting a tag, **Clear
captions**, **Remove banned words** and saving in **Compare prompts**. Typing in a single caption box makes no restore
point.

**Review what a run changed:** when a run ends, a **Review changes** button appears with the number of captions it
changed. Later, also after a restart, use **Captions ▸ Review last run…** (new look: the **Edit** menu). It shows only the changed
captions: the image, the caption before and the caption now. Removed words are struck out, added words underlined.

| Key | Action |
| --- | --- |
| `K` | Keep, go to the next |
| `R` | Revert to the caption before; again undoes that |
| `E` | Edit the caption |
| `Left` / `Right`, `Page Up` / `Page Down` | Previous / next |
| `Ctrl+Enter` in the box | Save and go to the next |
| `Esc` | Leave the box, or close |

**Bring captions back:** **Captions ▸ Restore points…** (new look: the **Edit** menu) lists the points by date, action
and number of captions. Pick one, compare before and now, tick what to bring back, then **Restore**. **Step through…** opens
the same window as the review.

- A caption that was changed after the run, by you or by another program, is marked "Changed since" and not ticked.
- A caption file that did not exist before is removed again when you restore it. Images are never touched.
- Restoring makes its own restore point, and `Ctrl+Z` takes it back.
- Points are kept for 30 days, and always the last 10. **Delete all…** removes them; your captions stay as they are.
- If a restore point can't be saved (a full disk, for example), the app asks before it goes on.
- Both are off while captioning runs.

## Shortcuts

| Shortcut | Action |
| --- | --- |
| `Ctrl+O` | Add images |
| `Ctrl+Shift+O` | Add folder |
| `Del` | Remove selected from list |
| `Space` | Large preview of the current image |
| `Ctrl+Enter` | Caption all |
| `Ctrl+Shift+Enter` | Caption selected |
| `Esc` | Stop captioning |
| `Ctrl+Z` / `Ctrl+Y` | Undo / redo a caption change |
| `Ctrl+H` | Find and replace in captions |
| `Ctrl+,` | Settings |
| `F6` / `Shift+F6` | New look: move between the prompt panel, the command bar and the grid, forwards or back |

## Themes

**View ▸ Light mode** switches between the dark (black and red) and light theme immediately. In the new look,
the sun or moon button on the rail does the same.

## The new look (2.4.0, preview)

Click **Try the new UI** at the right end of the toolbar. **Settings > Back to the old UI** goes back. Both
switches are live: the list, the selection, the filter, the prompt, a caption being typed, a running job and the
servers stay.

![The caption grid in the new look](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/Rulz-Training-Captioner/docs/screenshots/06-new-look.png)

<details>
<summary>Where everything moved to</summary>

| Old look | New look |
| --- | --- |
| **File** menu | **Add** (images, folder, folder with subfolders) and **Export** (Export dataset, Send folder to RulZ AI Trainer) in the header; Remove in the selection bar, Clear list in the **Edit** menu |
| **Edit** menu | The **Edit** menu at the end of the command bar; Undo and Redo are buttons in the header |
| **Captions** menu | **Caption all** in the header; its arrow has Caption selected and Re-caption flagged; Stop replaces it while a job runs. Review last run and Restore points are in the **Edit** menu |
| **Server** menu | **vast.ai** in the header; Start and Stop servers in **Activity** (click the ring at the top of the rail); Settings on the rail |
| **View** menu | Tags and words, Log and light or dark on the rail; Preview with Space |
| Show: (filter) | Chips with counts under the title: All, Missing, Captioned, Review, Failed, Not checked |
| Status bar | The totals under the title "Captions"; messages next to it and in Activity |
| Settings dialog | The Settings side panel: the same tabs as sections, **Apply**, then **Look** (Light mode, Page size, Back to the old UI) |

- The prompt panel folds to a strip with the button at its top right. **Save as** and **Delete** are in its **⋯** menu.
- Select images and a bar shows **Caption selected**, **Compare prompts**, **Export selected**, **Mark as
  checked** (when one is flagged), **Clear captions** and **Remove**.
- The Log button gets a red dot when a job writes to the log.
- **Esc** closes a side panel when the focus is in it; otherwise it stops a running job, as before.
- **F6** moves between the prompt panel, the command bar and the grid.
- **Page size** (Settings > Look) is 75 to 110 %, 90 % at first.

</details>

![Caption grid, light theme](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/Rulz-Training-Captioner/docs/screenshots/02-main-light.png)
