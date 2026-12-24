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

The download script checks each finished file against the sha256 Hugging Face lists for it; a damaged file is
renamed to `<name>.bad` and the script asks you to run it again.

and put a [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) CUDA build's files in a `llama.cpp` folder
here (or have LM Studio installed, or set `LLAMA_SERVER_EXE`).

## Start it

Double-click **`Start Image Crawler.bat`**. It:

1. loads the model once on **each** NVIDIA card with about 12 GB of memory or more (GPU 0 if none has; ports
   8080, 8081, …), reusing a vision llama-server already running on one of those ports; images are spread over
   all of them, so two GPUs check about twice as many per second,
2. waits for the model to load (about 10–20 s); a card that fails (e.g. busy with another program) is skipped,
3. starts the app (port 8000) and opens <http://127.0.0.1:8000> in your browser.

It runs with a system tray icon and no console window. Right-click the icon for Open in browser, Open log and Quit;
Quit asks first while a search or folder scan is still going, then stops the app and the model servers it started. A
model server that was already running before you launched is left running. Starting it again while it runs just opens
the browser. To run it in a console window as before, start it with `--console` (`Start Image Crawler.bat --console`),
or use the launcher's **Show console window** switch: closing that window (or pressing Ctrl+C) stops everything.

From a terminal, with options:

```powershell
powershell -ExecutionPolicy Bypass -File start_app.ps1 -Gpu 1 -NoBrowser
```

| Option | Default | |
|---|---|---|
| `-Gpu` | `all` | which cards get a copy of the model: `all`, or indexes as in `nvidia-smi` like `0` or `0,1` |
| `-Port` / `-LlamaPort` | `8000` / `8080` | app and model ports |
| `-TimeoutSec` | `180` | how long to wait for the model to load |
| `-NoBrowser` | off | don't open the browser |

## Using it

1. Choose **A website** (enter its address) or **A folder on this PC** (type the path or **Browse…**), describe
   what to keep, then **Generate checklist**.
2. Read the checklist the model wrote and tighten it if needed (e.g. add "drawings" or "soccer players" to
   EXCLUDE). Set the confidence to save at (0.8 is suggested for small body details like hands or eyes), a
   **minimum size in megapixels** (0 = any), the crawl limits and, for a website, which links to follow (see
   *Link patterns* below). To keep the description and checklist for next time, type a name and press
   **Save checklist** (see *Saved checklists* below).
3. **Crawl & Download** (or **Scan & Copy matches**). Matches appear as they're found, each with its size;
   Pause, Resume and Cancel at any time. Anything that went wrong (a page that failed, a site asking to slow
   down) shows under **Problems** as it happens. Reloading or reopening the page brings a running search back
   with its controls.
4. Use the slider to hide less certain matches and **Download shown as zip** (it starts at once; the zip is made
   while it downloads, and its `matches.json` lists every match of the run), or grab single images.
5. **Past searches** lists every earlier run (also from before a restart); **View** reopens its matches.

**Saved checklists** (since 1.10.0): **Save checklist** in step 2 keeps the description, tag name and checklist
under a name (it starts as the description). Saved checklists then show in step 1 as a list with **Use**,
**Rename** and **Delete**. **Use** fills the description and step 2 exactly as if the checklist had just been
generated, without asking the model, for a website or a folder alike. Saving under a name that is taken (capitals
don't count) asks whether to replace it. Up to 200 are kept, in `checklists.json` in the app folder (change it
with `CRAWLER_CHECKLISTS`). Deleting one never touches your past searches. A `checklists.json` that can't be read
is renamed to `checklists.json.bad-<date>-<time>` (never deleted or overwritten) and the list starts empty.

**Several descriptions** (since 1.11.0): **Add another description** in step 1 adds up to eight descriptions
to one search, each with its own **Generate checklist**, checklist, tag name and "Save if confidence" (tag names
must differ; a generated one that is taken gets `_2`, `_3` …). With more than one, choose whether a picture is
kept when **any** description matches or only when **all** do. Each description is its own model call (packing
several into one call changed the model's answers), so a search takes roughly 1–2 s per new image for each
description. A description counts only when the model said yes with at least its confidence; a confident "no"
never does. A match's confidence is that of its best passing description (any) or its weakest (all). The
matches page then has a chip per description: the slider applies to the chosen one, and **Download shown as
zip** gives one subfolder per description (a picture that matched two is in both; on disk it is one file). Each
match in `matches.json` (format 2) has every description's answer under `"tags"`. Runs from before 1.11.0 open,
list and zip as before.

**Near-duplicates** (since 1.11.0, websites and folders, Strict by default): resized or re-compressed copies of a
picture already checked in the same search (a thumbnail and its full-size original, the same photo as JPEG and
WebP) are skipped before the model and counted as *near-duplicates skipped*. A copy that is **larger** than the
one already checked is checked too, since the model can miss small details in a small copy; if it matches, it
is saved and the smaller match is marked replaced in `matches.json` (`"replaced_by"`) and no longer shown,
counted or zipped, but its file stays in the run folder. That happens only when the larger copy matched every
description the smaller one did. **Strict** treats pictures as copies when their 64-bit visual fingerprints
differ in at most 4 bits, **Loose** at most 8, and their shapes (width to height) within 2%. Crops and edited
copies are not caught. The fingerprint ignores colour, so recoloured copies count as the same picture; plain or
nearly empty pictures never do. A copy is skipped only once the one it copies has been checked; while that
one is still with the model the copy waits, and if checking it fails the copy is checked instead (an identical copy
too, once). A match is
replaced only by a copy of that match itself (its fingerprint is kept in `matches.json` as `"dhash"`). **Off**
checks every picture.

**Link patterns** (since 1.10.0, websites only): with the crawl limits, **Only follow links containing** and
**Never follow links containing** take one pattern per line, at most 20 lines of 200 characters each. A pattern
matches anywhere in the full link address, ignoring capitals; `*` matches any run of characters (`/gallery/*2024`),
and there are no regular expressions. With patterns in the first box a link must match one of them; a link that
matches the second box is never followed, even if it matches the first. Empty boxes follow every link on the
site. The start address is never filtered, nor are pictures. The patterns are saved with the run (in
`matches.json`, shown under a past search's matches), and links left out show as *links skipped (your link
patterns)*. If that leaves only the start page read, Problems says so. Folder scans ignore link patterns.

**Full-size originals** (on by default): for each picture the app first tries the full-size original — the
image file a thumbnail links to, or the address with the site's resize markers removed (Wikimedia,
WordPress `-300x200`, Shopify, Google/Blogger, `?w=…` CDN parameters) — and falls back to the page's own copy,
also when the site answers with a tiny or "not available" picture.
It also finds the full-size file behind a background-picture tile that is a link, the addresses galleries keep in
`data-full`, `data-zoom-image` and similar attributes, and plain text links that lead straight to a picture file.
Of links that differ only by a size in the file name (`-1024x768`), only the largest is downloaded.
At most two downloads per site run at once. If a site answers "too many requests" to a guessed original, the
app uses the page's copies for that site until it says to try again; if it says so for the page's own copy,
downloads from that site wait as long as it asks, then try once more. Either way it's noted under Problems.
Pictures served as AVIF are kept like any other format.

**Stay in this folder** (off by default): only follow links inside the start address's folder and below.
Starting at `example.com/gallery/cats` (or `.../cats/`, or `.../cats/index.html`) crawls `/gallery/cats/...`
but never `/gallery/dogs/` or the site's home page. Off, the crawler follows any link on the same site.
Either way, a link that redirects off the site (or out of the folder) is skipped once the crawler sees where
it landed, and so is a page **Respect robots.txt** rules out at its new address; they count as *pages skipped*.

**Follow Next page links** (ticked for a new search): when a page of a gallery or list has a "next page", "older
posts" or "load more" link, the next page is read too, at the same link depth, so it works even with Max link depth 0.
While both are waiting, the start page's next pages and the other links take turns. Max pages and Max images still
apply, and so do the other limits above, robots.txt and your link patterns: an *Only follow links containing* pattern
such as `/photos/` can stop the next pages at `/page/2`. Buttons that are not links are not pressed. *Next pages
followed* counts them. Searches made before 1.18.0 are run again without it.

**Respect robots.txt** (off by default): skips pages the site's robots.txt asks robots not to visit, and
(since 1.8.0) pictures too: each picture address is checked against the robots.txt of the site that serves it,
which may be another site than the page's (an image CDN). A blocked full-size original falls back to the page's
own copy; a picture with no allowed address is not downloaded and counts as *pictures skipped (robots.txt)*.
A picture address that redirects is checked again at every step (since 1.14.1), before the new address is asked for.
Problems names each site that blocked a picture, once.

**Review and teach** (since 1.12.0): on a finished search, the results have a **Matches** and a **Review** tab. Review
shows what was kept and what was *nearly* kept side by side. A **near-miss** is a picture the model judged without
error that was not saved as a match, where some description had at least a 0.2 chance of being a yes (a "no" at
confidence 0.8 counts, one at 0.81 does not; a "yes" under your slider counts). Website searches copy near-misses
into `<run>\_review\`; folder scans keep only a reference (path, hash, size) and read the original when you open
it, so a moved or deleted original shows as missing. The list is `_review\near_misses.json`, never `matches.json`.
At most 1,000 near-misses or 2 GB per search are kept; after that no more are added and the search says
*Near-miss limit reached (1,000 pictures or 2 GB); no more are kept for review.* Each picture has **Right** and
**Wrong** buttons (does it really match this description?); marks are per description, saved in
`<run>\labels.json` (`{"version":1,"labels":{description:{picture:true|false}}}`), and work on older searches too
(their `matches.json` is never changed). **Suggest a tighter checklist** sends the description's checklist and the
model's own words for the pictures you marked wrong (at most 50 examples, about 4,000 characters) to the model in
one text call and shows the old and new checklist side by side; the new one can be edited. **Re-check this
search** judges the pictures on disk again with the (edited) checklist into a **new** search folder named
`<date>_recheck_<first description>`; the old search is not touched. A folder scan's original that is gone is
skipped and counted under errors. **Export marked pictures** downloads a zip in the format
`image_detection\scripts\eval_labeled.py` reads (`labels.json` plus the pictures, for one description):

```powershell
Expand-Archive "<the zip>" labeled
python image_detection\scripts\eval_labeled.py --dir labeled   # precision and recall against your marks
```

**Only new images** (since 1.12.0): every search writes `seen.json.gz` in its folder: the addresses and
picture hashes it is finished with, including ones it skipped and ones that cannot be downloaded (not found, not a
picture). Pictures whose download failed for the moment (a timeout, a busy server), whose check or save failed, or
that were still waiting when you cancelled are not in it (since 1.17.2). **Run again, new images only** in Past
searches starts a new search with the same settings that skips an address in that list without downloading it, and
a picture whose hash is in it without judging it (*seen before, skipped*). Neither counts toward Max images.
**Folder re-runs skip by hash only** (the app reads each file to find its hash). A search made before 1.12.0 has no
list, so its pictures are downloaded again (ones the model already checked are instant, from the cache); the page
says so.

**Search queue** (since 1.12.0): **Add to queue** puts the search on the page, as filled in, into `queue.json` (next
to `checklists.json`; `CRAWLER_QUEUE`). Searches run one at a time in order, each starting when no search at all is
running (a search you start by hand is allowed and the queue waits for it). The queue panel shows each item's
state (waiting, running, done, failed, skipped), and can move waiting items up or down, remove them, **Pause**
and **Resume**, **Skip current** and **Clear finished**. After a restart the queue is paused (press Resume) and
an item that was running waits again. An item the app refuses to start (for example the same search is running)
is marked failed with the reason and the queue goes on; if the model isn't running the queue waits for it. The
page learns of changes by asking for the queue every 3 seconds while it is open (no push connection). A `queue.json`
that can't be read is moved aside as `queue.json.bad-<time>`; one written by a newer version is shown but never
changed.

**Sites that need a sign-in** (since 1.13.0): open **Sign-ins**, type the site and press **Open sign-in window**. A
normal Chromium window opens at the site; sign in there yourself (the app never sees your password), then press
**Save sign-in** (or **Discard**). Closing the window saves nothing until you press Save. Only the cookies of that
site and its subdomains are kept (a Google or other provider sign-in leaves its own cookies out), in `sessions\`
in the app folder, one file per site; they are never shown, logged, zipped or exported. A search of a site with a
saved sign-in shows **Use my saved sign-in for this site** (ticked); its pictures are then downloaded with the
session too. While signed in the crawl never opens addresses that look like log out, delete, remove, unsubscribe
or deactivate, also when a page or picture redirects there, and a start address like that is refused. After three
pages in a row that send it to a sign-in page, the search stops with "The site seems to have signed you out; sign
in again." **Forget** deletes a saved sign-in. Sign-ins can only be made or used from this PC itself, never from a
phone or another device (also with `--host 0.0.0.0`). Limits: some sites ban accounts that crawl; CAPTCHAs and
two-step sign-in still need you in the window; Google and some other providers may refuse an automated browser;
sign-in at a shared address such as `github.io` is refused.

What the sign-in guard covers: the crawler itself never opens a risky address, as a link, a start address or a
redirect step. Every request of a signed-in page and its frames (pictures, scripts, the page's own requests and
WebSockets) is checked by the browser, each redirect step included. A window the page opens gets every request blocked
and is closed at once, while the crawl's page stays where it is. Background workers do not start, and the page cannot
send requests meant to outlive it (beacons, pings).

Known limits: the guard is strong against ordinary sites, but not a guarantee against a page written to defeat it. A
site's own preloading markup (speculation rules, which prefetch or prerender pages in the background) is not checked:
no browser setting stops it, and it does the same to you when you visit that page in Chrome. A file such as a script or
picture is not refused for its name alone when the name is more than a risky word (`logout-modal.js` loads,
`logout.js` does not), so a site action dressed up as such a file (`/account/delete-user.js`) is not caught.

**Export as training dataset** (since 1.13.0): on a finished search, **Export as training dataset** copies the shown
pictures (the chosen description and **Show confidence**, as the zip) into an empty or new folder, each with a
same-name `.txt` caption written by the crawler's own model, the layout RulzTrainer and the Training Captioner use.
Options: a trigger word at the start of each caption, skip pictures smaller than a size, resize the long edge (never
enlarged), crop to a square around the subject (the model finds the subject's box; a centre crop when it gives
none), and the caption prompt (saved, with **Reset to default**). A picture that needs no change is copied
byte for byte, except GIF and HEIC, which RulzTrainer does not read: those always become PNG (the first frame of an
animated GIF). Others stay JPEG (quality 95) or become PNG. A full disk stops the export and says so. Nothing in the folder is ever overwritten and the originals are
never changed. Expect about 3 s per picture on the GPU (about 3.5 s with crop). Exports can only be started from
this PC itself.

**Send to Image Preparer**: on a finished search, **Send to Image Preparer** asks the RulZ AI Tools Suite launcher
to open the search's kept pictures in [RulZ Image Preparer](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Image-Preparer).
The launcher asks you first, and nothing is moved or copied. It sends every picture the training export would keep
(none hidden behind a larger copy), whatever **Show confidence** says; a cancelled or failed search can be sent too,
and the message says its list is incomplete. A search that is still running cannot be sent. The button shows only on
a page opened on this PC and only when the suite launcher is installed (it keeps a shortcut in
`%APPDATA%\RulZ AI Tools Suite\send`; `RULZ_SEND_DIR` names another folder, or blank for none). At most 20,000
pictures go at once.

**Confidence** is the model's own probability for its yes/no answer, so clear-cut images score ~1.00 and
borderline ones lower; the slider is most useful for subtle prompts.

Each run is saved to `output\<date>_<site or folder>_<tag>\` (`<tag>-and-<N>` with N more descriptions) with
the image files and `matches.json`. Folder
scans **copy** matches there; the scanned folder is never changed. If that disk fills up, the run pauses with a
message (the match it was saving is kept); free some space and press Resume.
Expect roughly 1–2 s per new image for each description; images checked before come from the cache instantly.

## Where things are

| Path | What |
|---|---|
| `crawler_app/` | the app: crawler, image fetcher, run pipeline, API and the web page (`static/index.html`) |
| `image_detection/` | the detection engine and the model files (`LLM/`, downloaded by `scripts/download_model.py`); see its README for the API and tuning knobs |
| `output/` | saved matches, one folder per run |
| `checklists.json` | your saved checklists (made when you save the first one) |
| `queue.json` | the search queue (made when you add the first search) |
| `sessions/` | saved site sign-ins (cookies), one file per site (`CRAWLER_SESSIONS`); never shared |
| `export_settings.json` | the training export's saved options and caption prompt |
| `logs/` | `llama-server-gpu<N>.log(.err)` and `crawler-app.log` from the launcher |
| `llama.cpp/` | the llama-server build the model runs in (optional: LM Studio's is used otherwise) |
| `.venv/` | the app's Python environment |

## Settings

Most people never need these. They are environment variables, read when the app starts; a value that isn't a
number falls back to the default. The detection engine's own knobs (model server, image size, cache) are in
[image_detection/README.md](image_detection/README.md).

| Variable | Default | |
|---|---|---|
| `CRAWLER_OUTPUT` | `output` here | where each run's folder is saved |
| `CRAWLER_CHECKLISTS` | `checklists.json` here | the file the saved checklists are kept in |
| `CRAWLER_QUEUE` | `queue.json` here | the file the search queue is kept in |
| `CRAWLER_QUEUE_TICK_S` | `1` | how often the queue looks for the next search to start (seconds) |
| `CRAWLER_FETCH_CONCURRENCY` | `6` | image downloads at once (still at most two per site) |
| `CRAWLER_FETCH_TIMEOUT_S` | `20` | seconds before one image download gives up |
| `CRAWLER_MAX_IMAGE_BYTES` | `41943040` (40 MB) | larger images are skipped |
| `CRAWLER_MAX_INFLIGHT_MB` | `512` | image data held at once between download and the model; downloads wait when it is full |
| `CLASSIFY_IN_FLIGHT` | `0` (three per model slot) | images being prepared or judged at once, and model calls at once (one per description and image) |
| `PAGE_TIMEOUT_S` | `30` | seconds before a page load gives up |
| `MAX_SCROLL_STEPS` | `30` | scroll steps per page to load lazy images |
| `CRAWLER_HEADLESS` | `1` | `0` shows the browser window while crawling |
| `CRAWLER_ALLOWED_HOSTS` | (unset) | host names the app answers to besides this PC's own, comma-separated; `*` = any |

## Tests

```powershell
python -m pytest crawler_app        # 1064 tests, real Chromium + a fake model; no GPU needed
python -m pytest image_detection    # 179 engine tests, no GPU needed
python image_detection\scripts\eval_labeled.py   # accuracy on your labeled images (see image_detection\README.md)
```

## Requirements

Windows, Python 3.11+, an NVIDIA GPU with ~12 GB or more, and a llama.cpp CUDA build: the `llama.cpp` folder here, LM
Studio's CUDA 12 backend, or `LLAMA_SERVER_EXE`. The start script uses `.venv` when it's there, otherwise
`python` on PATH. See [Install](#install).

## License

MIT, see [LICENSE](LICENSE). The RulZ name and logo are excluded; see [LOGO-NOTICE.md](LOGO-NOTICE.md).
