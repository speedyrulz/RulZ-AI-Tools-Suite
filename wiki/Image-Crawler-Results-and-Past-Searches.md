# Results and Past Searches

## While it runs

Counters show how many pictures were found, downloaded, checked and saved, with **Pause**, **Resume** and **Cancel**. Pictures or pages that fail are listed under **Problems**.

<details>
<summary>More details</summary>

**3. Progress** shows counters (**images found**, **downloaded**, **checked by model**, **from cache** for pictures
answered from memory, and **matches saved**; for websites also **pages crawled** and **pages queued**; a folder
search says **image files**, **read** and **unreadable files** instead), the page or file it's on, and **Pause**, **Resume** and
**Cancel**. Extra counters (full-size originals, below min size, too small, duplicates, download errors, model or
save errors, pages failed, pages skipped) appear once they're above zero. Pictures that couldn't be downloaded or
read, and pages that failed, are listed under **Problems** as they happen (click it to open the list; the newest 100
are kept); they don't stop the search ([what they mean](Image-Crawler-Troubleshooting#messages-under-problems)).

![A finished website search: the counters, one entry under Problems, and the first matches](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/rulz-image-crawler/screenshots/05-website-run.png)

The settings above are locked while a search runs. When it finishes, click **New search** to unlock them. If you
reload the page or close and reopen it, a search that is still running comes back with its counters, matches and
buttons.

If the disk the matches are saved to fills up, the search pauses with a message (the match it was saving is kept).
Free some space and click **Resume**.

</details>

## Matches

![Progress and matches in light mode](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/rulz-image-crawler/screenshots/03-light-mode.png)

Each match appears as soon as the model has checked it. It shows the picture, **how confident** the model is, a short reason, its size, where it came from, and a
**Download** link. Website matches also have a **Source page** link to the page the picture was on. Click a picture
to open it full size. For a large JPEG photo the card itself shows a small preview, to spare memory: to keep a
picture, use **Download** (or open it first), not your browser's "Save image as" or "Copy image" on the card, and do not
drag it out of the card: those give the preview.

- Drag the **Show confidence** slider to the right to hide the less certain matches. It starts at the search's
  **Save if confidence ≥** value.
- **Download shown as zip** downloads the matches you can currently see, in one zip file, with the search's
  `matches.json` (which lists every match of the search, including hidden ones).
  The download starts at once: the zip is put together while it downloads, so your browser may not show its total
  size.

## Where the files are

Every search gets its own folder inside the app's `output` folder, named after the date, the site or folder, and
the tag name. The **Saved to:** line above the pictures shows the exact folder. It holds the pictures plus a
`matches.json` file that lists every match with its confidence and where it came from.

Folder searches **copy** the matching pictures there; the folder you scanned is never changed.

## Past searches

The **Past searches** list at the bottom has every earlier search, including ones from before the app was restarted.
Click **View** to see its matches again, and **Refresh** to update the list. While you look at a past search,
**Back to current search** returns to the search you started last.

Each past search has **Run again, new images only** (see [below](#run-again-new-images-only)).

A search marked **Interrupted** was still running when the app was closed. The matches it saved are kept, and
running it again with the same checklist is quick because the pictures it already checked are remembered.

## Review and teach

**Near-misses.** Besides the matches, a search keeps the pictures the model turned down but was not sure about
(at least a 1 in 5 chance of a yes), so you can check them. Website searches keep a copy in a `_review` folder
inside the search's folder; folder searches only remember where the original is. A search keeps at most 1,000
near-misses or 2 GB of them, then says so and keeps no more. Near-misses never appear in the results, the match
count or **Download shown as zip**.

**The Review tab.** Open a finished search (or a past one) and click **Review**: matches and near-misses are shown
side by side. Mark each picture **Right** (it really matches the description) or **Wrong** (it does not); click
again to clear the mark. With several descriptions, the marks apply to the description chosen in the chips. Marks
are saved in `labels.json` in the search's folder.

**Teach it**, under the pictures:

- **Suggest a tighter checklist** sends the model the current checklist and its own reasons for each picture you
  marked as a mistake (a match marked Wrong, or a near-miss marked Right), and shows a new checklist next to the
  old one. Edit it as you like. It takes a few seconds and needs at least one mistake marked.
- **Re-check this run** judges the pictures this search already has (matches and near-misses) again with the new
  checklist. Nothing is downloaded, and the results go to a new search; this one stays as it is.
- **Export labels** downloads your marks with their pictures, ready for the accuracy check
  `image_detection\scripts\eval_labeled.py`.

Searches made before 1.12.0 have no near-misses, but their matches can still be marked and re-checked.

## Export as training dataset

Since 1.13.0. On a finished search, **Export as training dataset** copies the shown pictures (the chosen description
and **Show confidence** apply, as for the zip) into an empty or new folder. Each picture gets a same-name `.txt`
caption written by the crawler's own model: the layout RulzTrainer and the Training Captioner use.

Options:

- **Trigger word** at the start of each caption.
- Skip pictures smaller than a size.
- Resize the long edge (never enlarged).
- **Crop to a square around the subject**: the model finds the subject's box; a centre crop when it gives none.
- The caption prompt, saved for next time, with **Reset to default**.

A picture that needs no change is copied byte for byte, except GIF and HEIC pictures: RulZ AI Trainer does not read
those, so they always become PNG (the first frame of an animated GIF). Others stay JPEG (quality 95) or become PNG.
When the disk of the dataset folder is full, the export stops and says so. Nothing in the
folder is ever overwritten, and the original pictures are never changed. The export runs in the background with
progress and **Cancel**. Expect about 3 seconds per picture on the GPU (about 3.5 seconds with crop). Exports can
only be started on this PC itself.

## Run again, new images only

Every search from 1.12.0 on remembers which pictures it looked at. **Run again, new images only** on a past search
starts a new search with the same site or folder, settings and checklists, and skips every picture that search
already saw: on a website before downloading it, in a folder by its content. Progress shows **seen before,
skipped**. Chains work: running again from the re-run also skips what the first search saw. Pictures seen before do
not count toward **Max images**.

Pictures that could not be downloaded or checked at that moment, or that were still waiting when you cancelled, are
tried again (searches made with 1.17.2 or newer).

A search made before 1.12.0 has no such list: its pictures are downloaded again, but ones the model already checked
with the same checklist are instant. The list shows a note on those searches.

## Search queue

**Add to queue** next to the start button saves the search instead of starting it. The **Search queue** panel lists
the queued searches; they run one after another, never two at once, and the queue waits while any other search is
running. Use the arrows to reorder, **Remove** to take one out, **Pause queue** / **Resume queue**, **Skip current**
to stop the running one and go on, and **Clear finished**.

The queue is kept in `queue.json` in the app's folder. After the app restarts, the queue is paused until you click
**Resume queue**.
