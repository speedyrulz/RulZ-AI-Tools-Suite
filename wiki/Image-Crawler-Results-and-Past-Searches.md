# Results and Past Searches

## While it runs

Counters show how many pictures were found, downloaded, checked and saved, with **Pause**, **Resume** and **Cancel**.
Pictures or pages that fail are listed under **Problems**.

<details>
<summary>More details</summary>

**3. Progress** shows the page or file it's on, the buttons **Pause**, **Resume** and **Cancel**, and these counters:

| Counter | What it counts |
| --- | --- |
| **images found** (folder: **image files**) | Pictures found so far |
| **downloaded** (folder: **read**) | Pictures fetched from the site or read from the folder |
| **checked by model** | Pictures the model looked at |
| **from cache** | Pictures answered from memory |
| **matches saved** | Pictures that matched and were saved |
| **pages crawled**, **pages queued** | Website only: pages visited, and pages still to visit |

These appear only once they're above zero:

- **full-size originals**
- **below min size**, **too small**
- **duplicates**, **near-duplicates skipped**, **seen before, skipped**
- **near-misses kept**
- **download errors** (folder: **unreadable files**), **model or save errors**, **pages failed**
- **pages skipped (robots.txt or redirected away)**, **pictures skipped (robots.txt)**
- **links skipped (your link patterns)**

**Problems** lists pictures that couldn't be downloaded or read, and pages that failed, as they happen. Click it to
open the list; the newest 100 are kept. They don't stop the search
([what they mean](Image-Crawler-Troubleshooting#messages-under-problems)).

![A finished website search: the counters, one entry under Problems, and the first matches](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/rulz-image-crawler/screenshots/05-website-run.png)

The settings above are locked while a search runs. When it finishes, click **New search** to unlock them. If you
reload the page or close and reopen it, a search that is still running comes back with its counters, matches and
buttons.

If the disk the matches are saved to fills up, the search pauses with a message (the match it was saving is kept).
Free some space and click **Resume**.

</details>

## Time left and notifications

Since 1.21.0. A folder scan or re-check shows a progress bar and about how long is left. A website search shows the pages
read and the pictures checked and waiting, and gets the bar and the time once all its pages are read. The browser tab's
title shows the percentage, *Paused* or *Done*.

- The time is an estimate from the pace so far: it needs about 10 seconds and 5 pictures.
- Tick **Notify me when a search ends or pauses by itself** (off by default) for a notification when a search finishes,
  fails, or is paused because the model stopped or the disk is full. Queued searches count too. Your own **Pause** and
  **Cancel**, and tests, give none.
- The browser asks for permission the first time. The page must stay open, and it only notifies you while you are doing
  something else. A search you are not watching can be reported up to a minute late.
- No notification? See [Troubleshooting](Image-Crawler-Troubleshooting#no-notification-when-a-search-ends).

## Matches

![Progress and matches in light mode](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/rulz-image-crawler/screenshots/03-light-mode.png)

Each match appears as soon as the model has checked it. Its card shows:

- the picture; click it to open it full size
- **how confident** the model is, and a short reason
- its size and where it came from
- a **Download** link and, for website matches, a **Source page** link to the page the picture was on

> **To keep a picture, use Download** (or open it first). For a large JPEG photo the card itself shows only a small
> preview, to spare memory. Your browser's "Save image as" or "Copy image" on the card, or dragging the picture out of
> it, gives you the preview.

Above the cards:

- Drag the **Show confidence** slider to the right to hide the less certain matches. It starts at the search's
  **Save if confidence ≥** value.
- **Download shown as zip** downloads the matches you can currently see, in one zip file, with the search's
  `matches.json` (which lists every match of the search, including hidden ones).
  The download starts at once: the zip is put together while it downloads, so your browser may not show its total
  size.
- **Send to Image Preparer**, on a finished search, opens every kept picture in RulZ Image Preparer; the slider does
  not change what is sent. At most 20,000 pictures at once ([what it needs](Settings-and-Launcher-Updates#send-to)).

## Remove wrong matches

Since 1.19.0. On a finished search, each match has a **Remove** button. A removed match is left out of the match count,
the zip, **Export as training dataset**, **Send to Image Preparer** and **Re-check this run**.

- Nothing is deleted: the picture stays in the search's folder. **Show removed** shows the removed ones, and **Restore**
  puts one back.
- With several descriptions, Remove takes the picture out of the whole search.
- Remove does not mark the picture **Wrong**. In **Review** it stays visible with a "Removed" label, so you can still
  mark it.
- **Run again, new images only** still counts a removed picture as seen, so it does not come back.
- The list is kept in `removed.json` in the search's folder. If that file is damaged or can't be read, the page says so,
  shows every picture, and gives out no zip or export until it is fixed.

## Sort the matches

Since 1.19.0. **Sort by** above the cards changes the order of the matches, also while a search runs. Your choice is
remembered in the browser. It does not change the zip or the export.

## Where the files are

Every search gets its own folder inside the app's `output` folder, named after the date, the site or folder, and
the tag name. The **Saved to:** line above the pictures shows the exact folder. It holds the pictures plus a
`matches.json` file that lists every match with its confidence and where it came from.

Folder searches **copy** the matching pictures there; the folder you scanned is never changed.

## Past searches

The **Past searches** list at the bottom has every earlier search, including ones from before the app was restarted.
Click **View** to see its matches again, and **Refresh** to update the list. While you look at a past search,
**Back to current search** returns to the search you started last.

Each finished search except a re-check has **Run again, new images only** (see
[below](#run-again-new-images-only)).

What the marks mean when a search did not finish:

- **Cancelled**: you cancelled it, or it was still running when you quit the app.
- **Interrupted**: the app ended without shutting down (a crash, or its console window was closed).

Either way the matches it saved are kept, and running it again with the same checklist is quick because the pictures it
already checked are remembered.

## Review and teach

Tell the model what it got right and wrong, and let it suggest a better checklist.

**Near-misses.** Besides the matches, a search keeps the pictures it did not save but was not sure about (at least a
1 in 5 chance of a yes), so you can check them. A "yes" below **Save if confidence ≥** counts too.

- Website searches keep a copy in a `_review` folder inside the search's folder; folder searches only remember where
  the original is.
- A search keeps at most 1,000 near-misses or 2 GB of them, then says so and keeps no more.
- Near-misses never appear in the results, the match count or **Download shown as zip**.

**The Review tab.** Open a finished search (or a past one) and click **Review**: matches and near-misses are shown
side by side.

- Mark each picture **Right** (it really matches the description) or **Wrong** (it does not). Click again to clear the
  mark.
- With several descriptions, the marks apply to the description chosen in the chips.
- Marks are saved in `labels.json` in the search's folder.

**Teach it**, under the pictures:

- **Suggest a tighter checklist** sends the model the current checklist and its own reasons for each picture you
  marked as a mistake (a match marked Wrong, or a near-miss marked Right), and shows a new checklist next to the
  old one. Edit it as you like. It takes a few seconds and needs at least one mistake marked.
- **Re-check this run** judges the pictures this search already has (matches and near-misses) again with the new
  checklist. Nothing is downloaded, and the results go to a new search; this one stays as it is.
- **Export labels** downloads your marks with their pictures, ready for the accuracy check
  `image_detection\scripts\eval_labeled.py`. That check is for advanced users: it also needs the separate detection
  service running ([README](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/rulz-image-crawler/README.md#readme)).

**Suggested confidence** (since 1.19.0). Once at least 3 pictures are marked Right and 3 Wrong for a description, Review
shows two figures for the confidence the search used: how many of the kept pictures are right, and how many of the right
pictures were kept.

Next to it is the confidence that gives the best balance of the two on your marks. **Use this confidence** sets the
slider and is used by **Re-check this run**. The figures only cover the pictures you marked, so mark a fair mix; with
few marks they are a rough guide.

Searches made before 1.12.0 have no near-misses, but their matches can still be marked and re-checked.

## Export as training dataset

Since 1.13.0. On a finished search, **Export as training dataset** copies the shown pictures into an empty or new
folder. The chosen description and **Show confidence** apply, as for the zip.

Each picture gets a same-name `.txt` caption written by the crawler's own model: the layout RulzTrainer and the
Training Captioner use.

Options:

- **Trigger word** at the start of each caption.
- Skip pictures smaller than a size.
- Resize the long edge (never enlarged).
- **Crop to square around the subject**: the model finds the subject's box; a centre crop when it gives none.
- The caption prompt, saved for next time, with **Reset to default**.

Good to know:

- **Nothing in the folder is ever overwritten**, and the original pictures are never changed.
- A picture that needs no change is copied byte for byte. Others stay JPEG (quality 95) or become PNG.
- GIF and HEIC pictures always become PNG (the first frame of an animated GIF), because RulZ AI Trainer does not read
  them.
- When the disk of the dataset folder is full, the export stops and says so.
- The export runs in the background with progress and **Cancel**. Expect about 3 seconds per picture on the GPU (about
  3.5 seconds with crop).
- Exports can only be started on this PC itself.
- When pictures were left out (too small, no caption or unreadable), **Pictures left out** lists them and why.

**Save a source record file** (since 1.20.0, off by default) also writes `dataset-sources.json` into the folder: the
search, address and confidence of each picture, and what was left out and why. The addresses are web addresses, or file
paths on your PC for a folder search, so leave it off if you share the dataset and they must not go with it.

## One dataset from several searches

Since 1.20.0. Under **Past searches**, tick two or more finished searches and press **Export selected as one dataset**.
It works like the export above, with one trigger word for everything, and puts each picture in once: of identical,
resized and re-compressed copies only the largest is used.

- Every match of the searches goes in, whatever its confidence. Removed matches stay out.
- If you removed a picture in one search and another still keeps it, the window says so. Tick **Leave such pictures
  out** if you don't want it in the dataset either.
- Older pictures may first have to be compared (**Preparing**). You can cancel that; the folder is only made once there is
  something to put into it.
- At the end the window says how many repeats were left out. **Pictures left out** lists them, with links.
- The searches themselves are not changed.

## Run again, new images only

Every search from 1.12.0 on remembers which pictures it looked at. **Run again, new images only** on a past search
starts a new search with the same site or folder, settings and checklists, and skips every picture that search already
saw.

- On a website they are skipped before downloading, in a folder by their content. Progress shows
  **seen before, skipped**.
- Chains work: running again from the re-run also skips what the first search saw.
- Pictures seen before do not count toward **Max images**.

Pictures that could not be downloaded or checked at that moment, or that were still waiting when you cancelled, are
tried again (searches made with 1.17.2 or newer).

A search made before 1.12.0 has no such list: its pictures are downloaded again, but ones the model already checked
with the same checklist are instant. The list shows a note on those searches.

## Search queue

**Add to queue** next to the start button saves the search instead of starting it. The **Search queue** panel lists
the queued searches. They run one after another, never two at once, and the queue waits while any other search is
running.

| Button | What it does |
| --- | --- |
| The arrows | Move a waiting search up or down |
| **Remove** | Takes a waiting search out |
| **Watch** | Shows the running search |
| **View** | Opens a finished search |
| **Pause queue** / **Resume queue** | Stops the queue from starting the next search, or lets it go on |
| **Skip current** | Stops the running search and goes on |
| **Clear finished** | Takes the finished searches off the list |

The queue holds up to 100 searches, finished ones included. When it is full, use **Clear finished** or **Remove**.

The queue is kept in `queue.json` in the app's folder. After the app restarts, the queue is paused until you click
**Resume queue**.
