# RulZ Image Crawler

Crawl a website and keep only the images that match a description such as "women with red hair". A local
Qwen3-VL model judges every image; matches are saved to disk with a `matches.json` describing each one.

Part of the [RulZ AI Tools Suite](https://github.com/speedyrulz/RulZ-AI-Tools-Suite): the easiest way to install
it is the suite's launcher, which sets everything below up for you. Guide:
[the wiki](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Image-Crawler).

## Install

**With the RulZ AI Tools Suite launcher:** open *RulZ Image Crawler* and click **Install**. It installs Python if
needed, makes a Python environment in the app folder (`.venv`), installs the app, the Chromium browser it crawls
with and a llama.cpp CUDA build (`llama.cpp\`), and downloads the model (about 9.7 GB). Then **Launch**.

**By hand:**

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e .\image_detection -e .\crawler_app
.venv\Scripts\python.exe -m playwright install chromium
.venv\Scripts\python.exe image_detection\scripts\download_model.py   # about 9.7 GB; run again to resume
```

Then put the files of a [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) CUDA build in a `llama.cpp` folder
here (or have LM Studio installed, or set `LLAMA_SERVER_EXE`). Without one the model can't start.

The download script checks each finished file against the sha256 Hugging Face lists for it; a damaged file is
renamed to `<name>.bad` and the script asks you to run it again.

## Start it

Double-click **`Start Image Crawler.bat`**. It:

1. loads the model on each NVIDIA card with about 12 GB of memory or more,
2. waits for the model to load (about 10–20 s),
3. starts the app (port 8000) and opens <http://127.0.0.1:8000> in your browser.

It runs with a system tray icon and no console window. Right-click the icon for:

- **Open in browser**. Starting the app again while it runs does the same.
- **Open log**
- **Quit**: stops the app and the model servers it started. It asks first while a search or folder scan is still going.

<details>
<summary>Which cards and model servers it uses</summary>

- The model is loaded once on **each** card with enough memory, or on GPU 0 if none has, on ports 8080, 8081, …
- Images are spread over all of them, so two GPUs check about twice as many per second.
- A vision llama-server already running on one of those ports is reused. Quit leaves it running.
- A card that fails (e.g. busy with another program) is skipped.

</details>

### Console window

To run it in a console window instead, start it with `--console` (`Start Image Crawler.bat --console`), set
`RULZ_CONSOLE=1`, or use the launcher's **Show console window** switch. Closing that window (or pressing Ctrl+C) stops
everything.

### From a terminal

```powershell
powershell -ExecutionPolicy Bypass -File start_app.ps1 -Gpu 1 -NoBrowser
```

| Option | Default | |
|---|---|---|
| `-Gpu` | `all` | which cards get a copy of the model: `all`, or indexes as in `nvidia-smi` like `0` or `0,1` |
| `-Port` / `-LlamaPort` | `8000` / `8080` | app and model ports |
| `-TimeoutSec` | `180` | how long to wait for the model to load |
| `-NoBrowser` | off | don't open the browser |

### The app alone, or from another device

With a model server already running, start only the app, from this folder:

```powershell
.venv\Scripts\python.exe -m crawler_app --host 127.0.0.1 --port 8000 --log-level info   # these are the defaults
```

`--host 0.0.0.0` lets other devices on your network open the app. It is an option of this command only, not of the
start file or `start_app.ps1`.

**Warning:** there is no password. With `--host 0.0.0.0`, anyone on your network can use the app.

## Using it

1. Choose **A website** (enter its address) or **A folder on this PC** (type the path or **Browse…**), describe
   what to keep, then **Generate checklist**.
2. Read the checklist the model wrote and tighten it if needed (e.g. add "drawings" or "soccer players" to
   EXCLUDE). Then set:
   - the confidence to save at (0.8 is suggested for small body details like hands or eyes),
   - a **minimum size in megapixels** (0 = any) and the crawl limits,
   - for a website, which links to follow (see [Link patterns](#link-patterns)).
3. To try the checklist first, press [**Test on 20 pictures**](#test-on-20-pictures).
   **Crawl and download** (or **Scan and copy matches**) starts the search. Matches appear as they're found, each with
   its size. Pause, Resume and Cancel at any time.
4. Use the slider to hide less certain matches and **Download shown as zip**, or grab single images.
5. **Past searches** lists every earlier run (also from before a restart); **View** reopens its matches.

<details>
<summary>More about problems, reloading and the zip</summary>

- Anything that went wrong (a page that failed, a site asking to slow down) shows under **Problems** as it happens.
- Reloading or reopening the page brings a running search back with its controls.
- A search that was running when you quit the app shows as **Cancelled** under Past searches; **Interrupted** means the app
  ended without shutting down (a crash, for example). Either way the matches it saved are kept.
- The zip starts at once: it is made while it downloads. Its `matches.json` lists every match of the run (the ones you
  [removed](#remove-wrong-matches) are marked there, and their pictures left out).

</details>

### Test on 20 pictures

Since 1.21.0. **Test on 20 pictures** runs the search as filled in, stops after 20 pictures and shows every one with
the model's answer for each description: yes or no, the confidence, the reason, and how many would be kept. Nothing is
saved.

<details>
<summary>What a test does, and its limits</summary>

- It takes the first 20 pictures found this time (fewer when the source or your limits run out first). A website may
  serve other pictures the next time.
- A picture that fails or is too small for the model takes one of the 20 places and shows why. Pictures skipped before
  the model (below the minimum size, duplicates, near-duplicates) take none.
- Changing **Save if confidence** or any / all repaints the answers at once, without asking the model. After a change
  to a description or checklist, test again: the page says so.
- **Skip pictures already saved by past searches** and the seen list do not apply to a test.
- No folder, `matches.json`, near-misses or Past searches entry is made. The results are gone once you start something
  else, reload the page after the test has ended, or quit the app.
- The full search downloads the tested pictures again but does not judge them again (the answers are cached).

</details>

### Remove wrong matches

Since 1.19.0. On a finished search, **Remove** on a card takes a wrong or unwanted picture out of the search. **Show
removed** brings the removed cards back into view, dimmed, each with **Restore**.

<details>
<summary>What leaves a removed picture out, and where the list is kept</summary>

- Remove is for the whole search, every description. It does not mark the picture **Wrong**.
- Left out: the counts, the zip, the training export and its estimate, **Send to Image Preparer**, workflow job results,
  the match count under Past searches and **Re-check this run**. **Run again, new images only** still counts the picture
  as seen.
- It stays in the **Review** tab, labelled *Removed*, where you can still mark it.
- The picture file and `matches.json` are not touched. The list is `removed.json` in the search's folder.
- If that list can't be read (damaged, held by another program, or from a newer version), the search shows every picture
  and says why. The zip, export, Send to and re-check are refused until it can be read.
- A damaged list is kept as `removed.json.bad-<date>-<time>` when your next **Remove** starts a new one.

</details>

### Sort the matches

Since 1.19.0. **Sort by**, next to the confidence slider, orders the cards: **Order found** (the default), confidence,
size or source page.

<details>
<summary>How the order works</summary>

- With a description chosen, confidence is that description's, as on the card.
- Pictures with no size or source page go last. Equal ones stay in the order found.
- It works while a search runs, and on past searches. The browser remembers the choice.
- It changes the view only (Review's matches follow it), never the zip, an export or the files.

</details>

### Confidence, speed and saved files

**Confidence** is the model's own probability for its yes/no answer. Clear-cut images score ~1.00 and borderline ones
lower, so the slider is most useful for subtle prompts.

- **Speed:** roughly 1–2 s per new image for each description. Images checked before come from the cache instantly.
- **Where:** each run is saved to `output\<date>_<site or folder>_<tag>\` with the image files and `matches.json`.
  With N more descriptions the last part is `<tag>-and-<N>`.
- **Folder scans copy** matches there; the scanned folder is never changed.
- **Full disk:** the run pauses with a message (the match it was saving is kept). Free some space and press Resume.

### Saved checklists

Since 1.10.0. In step 2, type a name and press **Save checklist** to keep the description, tag name and checklist. You can
then use them again without asking the model. Deleting one never touches your past searches.

<details>
<summary>Using, renaming and storing them</summary>

- The name starts as the description. Saving under a name that is taken (capitals don't count) asks whether to replace
  it.
- Saved checklists show in step 1 as a list with **Use**, **Rename** and **Delete**.
- **Use** fills the description and step 2 exactly as if the checklist had just been generated, for a website or a
  folder alike.
- Up to 200 are kept, in `checklists.json` in the app folder (change it with `CRAWLER_CHECKLISTS`).
- A `checklists.json` that can't be read is renamed to `checklists.json.bad-<date>-<time>` (never deleted or
  overwritten) and the list starts empty.

</details>

### Several descriptions

Since 1.11.0. **Add another description** in step 1 puts up to eight descriptions in one search. Choose whether a
picture is kept when **any** description matches or only when **all** do.

<details>
<summary>How they are judged, shown and saved</summary>

- Each description has its own **Generate checklist**, checklist, tag name and **Save if confidence**.
- Tag names must differ; a generated one that is taken gets `_2`, `_3` …
- If you changed a checklist, **Remove** and **Generate checklist** ask before they drop it.
- Each description is its own model call (packing several into one call changed the model's answers), so a search takes
  roughly 1–2 s per new image for each description.
- A description counts only when the model said yes with at least its confidence. A confident "no" never does.
- A match's confidence is that of its best passing description (any) or its weakest (all).
- The matches page has a chip per description; the slider applies to the chosen one.
- **Download shown as zip** gives one subfolder per description. A picture that matched two is in both; on disk it is
  one file.
- Each match in `matches.json` (format 2) has every description's answer under `"tags"`. Runs from before 1.11.0 open,
  list and zip as before.

</details>

### Near-duplicates

Since 1.11.0, for websites and folders. Resized or re-compressed copies of a picture already checked in the same search
are skipped and counted as *near-duplicates skipped*.

| Setting | What counts as a copy |
|---|---|
| **Strict** (default) | the 64-bit visual fingerprints differ in at most 4 bits |
| **Loose** | they differ in at most 8 bits |
| **Off** | only identical files are skipped (*duplicates*); every other picture is checked |

<details>
<summary>What is and isn't a copy, and what happens to a larger one</summary>

Copies:

- Typical copies are a thumbnail and its full-size original, or the same photo as JPEG and WebP. They are skipped before
  the model.
- For Strict and Loose, the shapes (width to height) must also be within 2%.
- Crops and edited copies are not caught.
- The fingerprint ignores colour, so recoloured copies count as the same picture. Plain or nearly empty pictures never
  do.

A copy that is **larger** than the one already checked:

- It is checked too, since the model can miss small details in a small copy.
- If it matches, it is saved and the smaller match is marked replaced in `matches.json` (`"replaced_by"`). The smaller
  one is no longer shown, counted or zipped, but its file stays in the run folder.
- That happens only when the larger copy matched every description the smaller one did.
- A match is replaced only by a copy of that match itself (its fingerprint is kept in `matches.json` as `"dhash"`).

Timing:

- A copy is skipped only once the one it copies has been checked. While that one is still with the model, the copy
  waits.
- If checking the first one fails, the copy is checked instead (an identical copy too, once).

</details>

### Link patterns

Since 1.10.0, websites only. **Only follow links containing** and **Never follow links containing**, beside the crawl
limits, take one pattern per line. Empty boxes follow every link on the site.

<details>
<summary>Pattern rules</summary>

- At most 20 lines of 200 characters each per box.
- A pattern matches anywhere in the full link address, ignoring capitals.
- `*` matches any run of characters (`/gallery/*2024`). There are no regular expressions.
- With patterns in the first box, a link must match one of them.
- A link that matches the second box is never followed, even if it matches the first.
- The start address is never filtered, nor are pictures.
- The patterns are saved with the run (in `matches.json`, shown under a past search's matches).
- Links left out show as *links skipped (your link patterns)*. If that leaves only the start page read, Problems says so.
- Folder scans ignore link patterns.

</details>

### Full-size originals

On by default. For each picture the app first tries the full-size original and falls back to the page's own copy.

<details>
<summary>How originals are found, and sites that ask to slow down</summary>

The original is the image file a thumbnail links to, or the address with the site's resize markers removed: Wikimedia,
WordPress `-300x200`, Shopify, Google/Blogger, `?w=…` CDN parameters.

Since 1.18.0 it also finds:

- the picture file a background-picture tile links to;
- the addresses galleries keep in `data-full`, `data-zoom-image` and similar attributes;
- plain text links that lead straight to a picture file. Of links that differ only by a size in the file name
  (`-1024x768`), only the largest is downloaded.

The page's own copy is also used when the site answers with a tiny or "not available" picture. Pictures served as AVIF
are kept like any other format.

At most two downloads per site run at once. If a site answers "too many requests":

- to a guessed original, the app uses the page's copies for that site until it says to try again;
- to the page's own copy, downloads from that site wait as long as it asks, then try once more.

Either way it's noted under Problems.

</details>

### Stay in this folder

Off by default. Only follow links inside the start address's folder and below; off, the crawler follows any link on the
same site.

<details>
<summary>Example, and links that redirect</summary>

- Starting at `example.com/gallery/cats` (or `.../cats/`, or `.../cats/index.html`) crawls `/gallery/cats/...` but never
  `/gallery/dogs/` or the site's home page.
- On or off, a link that redirects off the site (or out of the folder) is skipped once the crawler sees where it landed.
  So is a page **Respect robots.txt** rules out at its new address. They count as *pages skipped*.

</details>

### Follow Next page links

Since 1.18.0, ticked for a new search. The "next page", "older posts" or "load more" links of a gallery are read on
without counting toward Max link depth. Max pages and Max images still apply.

<details>
<summary>How next pages are read</summary>

- It works even with Max link depth 0.
- The start page's next pages take turns with the other links, so a small Max pages reads some of both. A next link found
  on any other page waits with the ordinary links.
- Stay in this folder, robots.txt and your link patterns apply: an *Only follow links containing* pattern such as
  `/photos/` can stop the next pages at `/page/2`.
- Buttons that are not links are pressed only with [Press Load more](#press-load-more) ticked.
- *Next pages followed* counts them.
- Searches made or queued before 1.18.0, and workflow steps, run without it.

</details>

### Press Load more

Since 1.22.0, for websites, off by default. Tick **Press Load more and collect while scrolling** for pages that show
more pictures at the press of a button. Pictures are also collected after every scroll step, for lists that drop the
ones you have scrolled past. Searches are slower with it.

<details>
<summary>What is pressed, and the limits</summary>

- Only a button whose whole label is a known English phrase: *Load more*, or *Load / Show / View / See more* followed
  by *images, photos, pictures, pics, results, posts* or *items*. A bare *Show more*, *View more* or *See more* is tried
  after those, because it often opens a filter list instead. *Show more comments* is not pressed. Arrows, icons and a
  count such as *(24)* around the words are fine, a price is not: *Load more $4.99* is not pressed.
- Never a button nobody can see, such as one in a folded-up box or placed outside the page. One behind a cookie banner is
  pressed.
- Never a button in a form, and never a link to another address. [Follow Next page links](#follow-next-page-links) reads
  such a link when it says *Load more*, alone or with *images, photos* or *results*, or *Show more results*. Links with
  other words, such as *Show more photos*, are ordinary links.
- A press cannot leave the page, and windows it opens are closed.
- At most 20 presses and 90 seconds of extra time a page. A button that adds no picture is not pressed again, and after
  3 such presses the app stops pressing on that page.
- The pictures a search without this option finds come first, also under **Max images**. Then come the others, in the
  order they came into view, and what the page shows at the end.
- When it isn't sure that a picture was only a placeholder, it is taken too, so an extra small or blurred one can appear.
- Pictures can still be missed: when a page puts the next ones in the same places as it is scrolled, without a press, the
  earlier ones can be taken for placeholders. A list that fills in only after it was scrolled past can lose some too, and
  so can one that each press replaces, on a page with many other pictures.
- With [Follow Next page links](#follow-next-page-links) on, a Next page whose pictures the presses most likely loaded
  already is read as an ordinary link. That is when they added at least half as many pictures as the page had,
  so a large box of related pictures can be mistaken for the Next page.
- It stops early once the page has enough pictures for **Max images** (a test of 20 pictures: once a page has 60).
- **Never with a saved sign-in:** the box is off while **Use my saved sign-in** is ticked.
- With [Respect robots.txt](#respect-robotstxt) on, the data a page fetches or sends after a press is checked too, and
  pages have no shared workers, whose requests can't be checked. Problems says once when something was not loaded.
- *Load more presses* counts them, as each page is finished. **Pause** takes effect after the current page, which can
  now take longer.
- Searches made or queued before 1.22.0, and workflow steps, run without it.

</details>

### Respect robots.txt

Off by default. Skips the pages, and since 1.8.0 the pictures, that a site's robots.txt asks robots not to visit.

<details>
<summary>How pictures are checked</summary>

- Each picture address is checked against the robots.txt of the site that serves it, which may be another site than the
  page's (an image CDN).
- A blocked full-size original falls back to the page's own copy.
- A picture with no allowed address is not downloaded and counts as *pictures skipped (robots.txt)*.
- A picture address that redirects is checked again at every step (since 1.14.1), before the new address is asked for.
- Problems names each site that blocked a picture, once.

</details>

### Review and teach

Since 1.12.0. On a finished search, the results have a **Matches** and a **Review** tab. Review shows what was kept and
what was *nearly* kept side by side; mark pictures **Right** or **Wrong** and let the model tighten the checklist.

- **Right** and **Wrong** answer: does this picture really match the description?
- **Suggest a tighter checklist** writes a new checklist from the model's mistakes: a match you marked Wrong, or a
  near-miss you marked Right. Without one of those the button stays off.
- **Re-check this run** judges the pictures on disk again with the new checklist, into a **new** search folder. The old
  search is not touched.

<details>
<summary>What a near-miss is, and where near-misses are kept</summary>

A **near-miss** is a picture the model judged without error that was not saved as a match, where some description had at
least a 0.2 chance of being a yes:

- a "no" at confidence 0.8 counts, one at 0.81 does not;
- a "yes" below that description's **Save if confidence** counts. The results slider changes nothing here.

Where they are kept:

- Website searches copy near-misses into `<run>\_review\`.
- Folder scans keep only a reference (path, hash, size) and read the original when you open it, so a moved or deleted
  original shows as missing.
- The list is `_review\near_misses.json`, never `matches.json`.
- At most 1,000 near-misses or 2 GB per search are kept. After that no more are added and the search says *Near-miss limit
  reached (1,000 pictures or 2 GB); no more are kept for review.*

</details>

<details>
<summary>Marks, suggestions and re-checks in detail</summary>

- Marks are per description, saved in `<run>\labels.json`
  (`{"version":1,"labels":{description:{picture:true|false}}}`). They work on older searches too, whose `matches.json` is
  never changed.
- **Suggest a tighter checklist** sends the description's checklist and the model's own words for its mistakes (at most
  50 examples, about 4,000 characters) to the model in one text call. The old and new checklist show side by side, and the
  new one can be edited.
- **Re-check this run** names the new folder `<date>_recheck_<first description>`.
- In a re-check, a folder scan's original that is gone is skipped and counted under errors.

</details>

<details>
<summary>Measure accuracy against your marks (Export labels)</summary>

**Export labels** (shown once a picture is marked) downloads a zip in the format
`image_detection\scripts\eval_labeled.py` reads: `labels.json` plus the pictures, for one description.

The script talks to the separate detection service on port 8090, which the app does not start. With the app running (the
service uses its model on port 8080), run this in the app folder and leave the window open:

```powershell
.venv\Scripts\python.exe -m image_detection
```

Then, in a second window, also in the app folder:

```powershell
Expand-Archive "<the zip>" labeled
.venv\Scripts\python.exe image_detection\scripts\eval_labeled.py --dir labeled   # precision and recall against your marks
```

</details>

### Suggested confidence

Since 1.19.0. In the **Review** tab, once 3 pictures of a description are marked **Right** and 3 **Wrong**, a box shows how
well the search's confidence separates them, and suggests a better one.

- **Precision:** of the marked pictures that confidence would keep, how many are right.
- **Recall:** of the pictures you marked Right, how many it keeps.

<details>
<summary>How it is worked out, and Use this confidence</summary>

- Only the pictures you marked are measured, so the figures are a guide, not a promise for the rest.
- The suggestion is the confidence with the best balance of the two (the F1 score).
- A picture the model said no to is never kept, so one marked Right lowers recall at every confidence.
- **Use this confidence** moves the Matches slider and is what **Re-check this run** then uses; **Clear** puts the
  re-check back to the search's own. Below that, it applies to the re-check only. Nothing saved changes.
- Removed pictures count in the figures, but a re-check leaves them out, so its result can differ.

</details>

### Only new images

Since 1.12.0. **Run again, new images only** in Past searches starts a new search with the same settings that skips the
pictures the earlier one was finished with. Finished searches have the button, except re-checks.

<details>
<summary>What counts as seen</summary>

Every search writes `seen.json.gz` in its folder, with the addresses and picture hashes it is finished with.

- **In the list:** also pictures it skipped and ones that cannot be downloaded (not found, not a picture).
- **Not in the list** (since 1.17.2): pictures whose download failed for the moment (a timeout, a busy server), whose
  check or save failed, or that were still waiting when you cancelled.
- An address in the list is skipped without downloading it. A picture whose hash is in it is skipped without judging it.
  Both show as *seen before, skipped*, and neither counts toward Max images.
- **Folder re-runs skip by hash only** (the app reads each file to find its hash).
- A search made before 1.12.0 has no list, so its pictures are downloaded again (ones the model already checked are
  instant, from the cache). The page says so.

</details>

### Skip pictures already saved

Since 1.20.0, for websites and folders. Tick **Skip pictures already saved by past searches** (off by default) to leave
out what any search in the output folder has saved, whatever that search was for. A counter shows how many were skipped,
and opening it lists them, each with a link to the copy you already have.

<details>
<summary>What counts as already saved, and what the first search costs</summary>

- A picture is skipped when a past search saved the very same file, or a resized or re-compressed copy of it that is at
  least as large (the **Strict** rule of [Near-duplicates](#near-duplicates), whatever that box says).
- A **larger** copy than the one you have is still checked, and saved if it matches. The smaller one stays as it is.
- Saved means listed in a search's `matches.json` with its file still on disk, [removed](#remove-wrong-matches) pictures
  included. Near-misses do not count.
- Skipped pictures count toward **Max images**.
- They do not go into the new search's list of seen pictures: delete the older search, and **Run again, new images only**
  checks them again.
- A re-check never skips anything.
- Older searches kept no fingerprints for some pictures. The first search with the box ticked works them out, which can
  take a while with many searches: it shows how far it is and can be cancelled. They are kept in `fingerprints.json`;
  the folders of past searches are not changed.
- The list is `already_saved.json` in the new search's folder. It holds the first 1,000.

</details>

### Time left and notifications

Since 1.21.0. A folder scan or re-check shows a progress bar and the time left. A website search shows pages read and
pictures checked and waiting, then the bar and time left once all pages are read. The browser tab's title shows the
percentage, *Paused* or *Done*.

Tick **Notify me when a search ends or pauses by itself** (off by default, remembered) for a browser notification.

<details>
<summary>When a time and a notification appear</summary>

- With **new images only** on a folder, the total is "up to" until every file was looked at.
- The time left is an estimate from the pace so far. It needs about 10 seconds and 5 pictures, and shows none while the
  search is paused.
- You are told when a search finishes, fails, or is paused by the app (the model stopped, the disk is full), queued
  searches included. Never for your own **Pause** or **Cancel**, a test, or searches already finished when the page was
  opened.
- Only while the tab is open and not in front. The browser asks for permission when you tick the box.
- Windows Focus Assist (Do not disturb) and notification settings can hide notifications.
- A search you are not watching on the page can be reported up to a minute late.
- It works on this PC (`127.0.0.1` or `localhost`), not from another device over the network.

</details>

### Search queue

Since 1.12.0. **Add to queue** saves the search on the page, as filled in. Queued searches run one at a time, in order.
After a restart the queue is paused: press **Resume queue**.

<details>
<summary>Queue buttons, limits and rules</summary>

| Button | What it does |
|---|---|
| Up, Down, Remove | move or remove a waiting search |
| **Pause queue** / **Resume queue** | stop or go on starting searches |
| **Skip current** | skip the running search |
| **Clear finished** | remove the searches that are done, failed or skipped |
| **Watch** / **View** | show the running search / open a finished one |

- The queue holds up to 100 searches, finished ones included until you clear them.
- Each item shows its state: waiting, running, done, failed or skipped.
- A search starts when no search at all is running. One you start by hand is allowed, and the queue waits for it.
- After a restart, an item that was running waits again.
- An item the app refuses to start (for example the same search is running) is marked failed with the reason, and the
  queue goes on. If the model isn't running, the queue waits for it.
- The page asks for the queue and the searches every 3 seconds while it is open (no push connection).
- It is saved in `queue.json`, next to `checklists.json` (change it with `CRAWLER_QUEUE`). One that can't be read is
  moved aside as `queue.json.bad-<date>-<time>`; one written by a newer version is shown but never changed.

</details>

### Sites that need a sign-in

Since 1.13.0. You sign in once in a window the app opens, and searches of that site can use the session.

1. Open **Sign-ins**, type the site and press **Open sign-in window**. A normal Chromium window opens at the site.
2. Sign in there yourself. The app never sees your password.
3. Press **Save sign-in** (or **Discard**). Closing the window saves nothing until you press Save.
4. A search of that site now shows **Use my saved sign-in for this site** (ticked). Its pictures are then downloaded with
   the session too.

**Forget** deletes a saved sign-in.

**Before you use it:**

- Some sites ban accounts that crawl.
- CAPTCHAs and two-step sign-in still need you in the window.
- Google and some other providers may refuse an automated browser.
- Sign-in at a shared address such as `github.io` is refused.
- Sign-ins can only be made or used from this PC itself, never from a phone or another device (also with
  `--host 0.0.0.0`).

**What is saved:** only that site's own cookies and stored page data (localStorage). That covers the site, its subdomains
and its parent domain (`example.com` for `members.example.com`). A Google or other provider sign-in leaves its own out.

They are kept in `sessions\` in the app folder, one file per site, and are never shown, logged, zipped or exported.
**Keep that folder private:** the files hold your login.

**The sign-in guard:** while signed in, the crawl never opens addresses that look like log out, delete, remove,
unsubscribe or deactivate, also when a page or picture redirects there. A start address like that is refused.

**Known limits of the guard:** it is strong against ordinary sites, but not a guarantee against a page written to defeat
it.

- A site's own preloading markup (speculation rules, which prefetch or prerender pages in the background) is not checked.
  No browser setting stops it, and it does the same to you when you visit that page in Chrome.
- A file such as a script or picture is not refused for its name alone when the name is more than a risky word
  (`logout-modal.js` loads, `logout.js` does not). So a site action dressed up as such a file
  (`/account/delete-user.js`) is not caught.

<details>
<summary>What the guard checks, and being signed out</summary>

- The crawler itself never opens a risky address, as a link, a start address or a redirect step.
- Every request of a signed-in page and its frames (pictures, scripts, the page's own requests and WebSockets) is checked
  by the browser, each redirect step included.
- A window the page opens gets every request blocked and is closed at once, while the crawl's page stays where it is.
- Background workers do not start, and the page cannot send requests meant to outlive it (beacons, pings).
- After three pages in a row that send it to a sign-in page, the search stops with "The site seems to have signed you out;
  sign in again."

</details>

### Export as training dataset

Since 1.13.0. On a finished search, this copies the shown pictures into an empty or new folder, each with a same-name
`.txt` caption written by the crawler's own model. RulzTrainer and the Training Captioner use this layout.

Nothing in the folder is ever overwritten and the originals are never changed.

<details>
<summary>Options, file types and speed</summary>

The shown pictures are those of the chosen description and **Show confidence**, as in the zip. Options:

- a trigger word at the start of each caption;
- skip pictures smaller than a size;
- resize the long edge (never enlarged);
- crop to a square around the subject: the model finds the subject's box, with a centre crop when it gives none;
- the caption prompt (saved, with **Reset to default**).

File types:

- A picture that needs no change is copied byte for byte, except GIF and HEIC, which RulzTrainer does not read. Those
  always become PNG (the first frame of an animated GIF).
- Others stay JPEG (quality 95) or become PNG.

Good to know:

- Expect about 3 s per picture on the GPU (about 3.5 s with crop).
- A full disk stops the export and says so.
- Exports can only be started from this PC itself.
- Since 1.20.0, **Save a source record file** (off by default) writes `dataset-sources.json` into the folder: the search,
  web addresses and confidence of each picture, and what was left out and why. For a folder search the addresses are
  file paths on this PC. Leave it off when they must not travel with the dataset.

</details>

### One dataset from several searches

Since 1.20.0. Tick two or more finished searches under **Past searches** and press **Export selected as one dataset**.
It is the training export above, into one empty or new folder, with each picture once: of identical, resized and
re-compressed copies, the largest is kept.

<details>
<summary>What goes in, repeats and removed pictures</summary>

- Every picture the searches keep goes in, whatever its confidence, with one trigger word for all of them.
- Copies are found with the **Strict** rule of [Near-duplicates](#near-duplicates). Plain or nearly empty pictures count
  as copies only when the files are identical.
- Older pictures without a fingerprint are compared first (**Preparing**), with progress and **Cancel**. Until then the
  numbers in the window can change. The folder is only made once there is something to put into it.
- [Removed](#remove-wrong-matches) pictures stay out. If another of the searches still keeps one, the window says so and
  **Leave such pictures out** takes it out of the dataset too.
- When it is done, the window says how many repeats were left out, and **Pictures left out** lists them and the others.
- The searches' folders are not changed. Up to 200 searches can be picked.

</details>

### Send to Image Preparer

On a finished search, **Send to Image Preparer** asks the RulZ AI Tools Suite launcher to open the search's kept pictures
in [RulZ Image Preparer](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Image-Preparer). The launcher asks you
first, and nothing is moved or copied.

<details>
<summary>What is sent, and when the button shows</summary>

- It sends every picture the training export would keep (none hidden behind a larger copy), whatever **Show confidence**
  says. At most 20,000 pictures go at once.
- A cancelled or failed search can be sent too, and the message says its list is incomplete. A search that is still
  running cannot be sent.
- The button shows only on a page opened on this PC and only when the suite launcher is installed. The launcher keeps a
  shortcut in `%APPDATA%\RulZ AI Tools Suite\send`; `RULZ_SEND_DIR` names another folder, or blank for none.

</details>

## Where things are

| Path | What |
|---|---|
| `crawler_app/` | the app: crawler, image fetcher, run pipeline, API and the web page (`static/index.html`) |
| `image_detection/` | the detection engine and the model files (`LLM/`, downloaded by `scripts/download_model.py`); see its README for the API and tuning knobs |
| `output/` | saved matches, one folder per run |
| `checklists.json` | your saved checklists (made when you save the first one) |
| `fingerprints.json` | fingerprints of older saved pictures, so each is worked out once; safe to delete |
| `queue.json` | the search queue (made when you add the first search) |
| `sessions/` | saved site sign-ins (cookies and stored page data), one file per site (`CRAWLER_SESSIONS`); keep it private, the app never shares it |
| `export_settings.json` | the training export's saved options and caption prompt |
| `logs/` | `start_app.log` (starting up, and what **Open log** shows; only with the tray icon, a console window shows those lines itself), `llama-server-gpu<N>.log(.err)` (the model, one per card) and `crawler-app.log` (the app) |
| `llama.cpp/` | the llama-server build the model runs in (optional: LM Studio's is used otherwise) |
| `.venv/` | the app's Python environment |
| `rulz-jobs.json`, `crawler_app/jobs.py` | let the suite run a search as a workflow step, without the page (see [the job contract](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/docs/job-contract.md)) |

## Settings

Most people never need these. They are environment variables, read when the app starts; a value that isn't a
number falls back to the default. The detection engine's own knobs (model server, image size, cache) are in
[image_detection/README.md](image_detection/README.md).

| Variable | Default | |
|---|---|---|
| `CRAWLER_OUTPUT` | `output` here | where each run's folder is saved |
| `CRAWLER_CHECKLISTS` | `checklists.json` here | the file the saved checklists are kept in (`fingerprints.json` goes beside it) |
| `CRAWLER_QUEUE` | `queue.json` here | the file the search queue is kept in |
| `CRAWLER_SESSIONS` | `sessions` here | the folder the saved sign-ins are kept in; the app doesn't start when it is inside the output folder |
| `CRAWLER_EXPORT_SETTINGS` | `export_settings.json` here | the file the training export's saved options are kept in |
| `CRAWLER_QUEUE_TICK_S` | `1` | how often the queue looks for the next search to start (seconds) |
| `CRAWLER_FETCH_CONCURRENCY` | `6` | image downloads at once (still at most two per site) |
| `CRAWLER_FETCH_TIMEOUT_S` | `20` | seconds before one image download gives up |
| `CRAWLER_MAX_IMAGE_BYTES` | `41943040` (40 MB) | larger images are skipped; a download's size is checked after it finishes, so this does not limit traffic or memory |
| `CRAWLER_MAX_INFLIGHT_MB` | `512` | image data held at once between download and the model; downloads wait when it is full |
| `CLASSIFY_IN_FLIGHT` | `0` (three per model slot) | images being prepared or judged at once, and model calls at once (one per description and image) |
| `MIN_SHORT_EDGE` | `96` | pictures with a shorter side under this many pixels are skipped as too small (the detection engine uses it too) |
| `PAGE_TIMEOUT_S` | `30` | seconds before a page load gives up |
| `MAX_SCROLL_STEPS` | `30` | scroll steps per page to load lazy images |
| `CRAWLER_HEADLESS` | `1` | `0` shows the browser window while crawling |
| `CRAWLER_ALLOWED_HOSTS` | (unset) | host names the app answers to besides this PC's own, comma-separated; `*` = any |

## Tests

From this folder. The first line adds pytest to the app's environment; no test needs a GPU.

```powershell
.venv\Scripts\python.exe -m pip install -e ".\image_detection[test]" -e ".\crawler_app[test]"
.venv\Scripts\python.exe -m pytest crawler_app        # real Chromium + a fake model
.venv\Scripts\python.exe -m pytest image_detection    # the detection engine
```

`image_detection\scripts\eval_labeled.py` measures accuracy on your own labeled images. It needs the real model and the
detection service running; see [image_detection/README.md](image_detection/README.md).

## Requirements

- Windows
- Python 3.11+
- an NVIDIA GPU with ~12 GB or more
- a llama.cpp CUDA build: the `llama.cpp` folder here, LM Studio's CUDA 12 backend, or `LLAMA_SERVER_EXE`

The start script uses `.venv` when it's there, otherwise `python` on PATH. See [Install](#install).

## License

MIT, see [LICENSE](LICENSE). The RulZ name and logo are excluded; see [LOGO-NOTICE.md](LOGO-NOTICE.md).
