# Troubleshooting

## The page says "The model isn't running"

The AI model isn't loaded.

1. Right-click the tray icon and choose **Quit**.
2. Launch the app again from the launcher.
3. If it happens again, read the log (tray icon > **Open log**) and the other [log files](#log-files).

To get a console window back, turn on **Show console window** in the launcher or start the app with `--console`.

**The model stopped** appears when the model stops during a search. The search pauses; nothing it saved is lost.

- If the model comes back, click **Resume**.
- If it doesn't, quit the app from its tray icon and launch it again. The search then shows as **Cancelled** under Past
  searches (**Interrupted** if the app was ended by force), with its matches kept.

**Can't reach the app server** means the app itself has stopped.

- Usually it was quit from its tray icon (or, in a console window, that window was closed).
- **Open log** on the tray icon shows why it stopped. If the icon is gone, look in the [log files](#log-files).
- Launch the app again.

## The log or console shows red text

Read the error lines in the log (tray icon > **Open log**), or in the console if you started the app with
**Show console window** on. The table explains the common ones and what to do.

<details>
<summary>Show the messages</summary>

Read the red lines, and the lines printed under *… stopped unexpectedly* (the last lines of that model server's
log). The common ones:

| Message | What to do |
| --- | --- |
| *The model isn't downloaded yet* | The setup didn't finish downloading the model. In the launcher, open the app's **⋯** menu and click **Repair (run setup again)**; the download resumes |
| *No llama-server.exe found* | The program that runs the model is missing. Reinstall with **llama.cpp (CUDA 13 build)** ticked, or install LM Studio |
| *Python is not on PATH* | Use **Repair** in the launcher, which sets up Python and the app's environment again |
| *did not become ready within 180 s* | The graphics card is busy or out of memory. Close games, other AI apps or models loaded in LM Studio, then launch again |
| *GPU 1 is not available … continuing without it* | Just a warning: that card was busy, so the app uses the others and frees what it had loaded there |
| *GPU 1 has only … MiB free* (yellow) | Another program is using that card's memory, so the model may not fit or may run slowly there. Close it if the card isn't used |
| *Port 8080 is used by another program* | Something else on this PC answers on the model's port. Close it, or start with `start_app.ps1 -LlamaPort 8090` |
| *Port 8080 runs a llama-server whose model can't read images* | Another llama-server (from a different app) holds the port with a text-only model. Stop it, or use `-LlamaPort` |

</details>

## Chromium could not be started, or stopped

- *Chromium, the browser that searches websites, could not be started*: try again. If it still doesn't start, use **⋯ ▸
  Repair (run setup again)** in the launcher. Folder scans and past searches work without it.
- *Chromium, the browser that searches websites, stopped in the middle of the search*: what was saved is kept. **Run again,
  new images only** under Past searches looks for the rest.

## The install stopped while downloading the model

The model is 9.7 GB. Use **⋯ ▸ Repair (run setup again)**: it carries on from where it stopped.

## Nothing matches, or too much does

Edit the checklist ([how](Image-Crawler-Searches-and-Settings#the-checklist)): add unwanted things to EXCLUDE, or
make REQUIRE less strict. Check **Save if confidence ≥** and **Min size** too.
[Test on 20 pictures](Image-Crawler-Searches-and-Settings#test-on-20-pictures) shows what a change does before you search.

## A website gives few or no pictures

- **The site needs you to log in?** Save a sign-in first:
  [Sites that need a sign-in](Image-Crawler-Searches-and-Settings#sites-that-need-a-sign-in).
- Some sites block automatic visitors; the app can't see those pictures.
- **Respect robots.txt** skips pages, and pictures, the site asks robots not to visit. Pictures often come from a
  separate picture server, whose own robots.txt counts for them.
- Raise **Max pages** and **Max link depth** to go further into the site.
- A gallery stops after a few pages? Tick **Follow Next page links** and raise **Max pages**.
- Only the first batch of a gallery with a **Load more** button? Tick **Press Load more and collect while scrolling**
  ([how](Image-Crawler-Searches-and-Settings#press-load-more)).
- **Stay in this folder** keeps the app out of pages above or beside the start address; untick it to roam the whole site.
- "Asked us to slow down" under **Problems** means the site is slowing the app down; raise **Delay between pages**.
- With **Respect robots.txt** on, a site whose robots.txt gives a server error counts as closed to the app.

## Messages under Problems

Messages about single pictures or pages; the search carries on.

<details>
<summary>Show the messages</summary>

| Message | Meaning |
| --- | --- |
| *image too large to check* | Over about 179 megapixels (huge maps and scans): too big to open safely, so it's skipped |
| *image too large* | The file is over 40 MB, so it's skipped |
| *unsupported image type* | An SVG drawing, an icon, a HEIC or TIFF file, or not a picture at all |
| *blocked by robots.txt* | With **Respect robots.txt** on, the site asks robots not to visit that page, so it's skipped |
| *fetch failed: HTTP 404* (or another number) | The site wouldn't give that picture; if the page showed a smaller copy, the app tried that too |
| *… asked us to slow down; waiting …* | The site said "too many requests": downloads from it pause for as long as it asked, then carry on |
| *… asked us to slow down; using the page's copies …* | The site refused a full-size original, so the app saves the page's own copies for a while |
| *robots.txt on … answered HTTP 5xx* | With **Respect robots.txt** on, the site counts as closed while its robots.txt is broken; untick it to search the site anyway |
| *blocked by robots.txt: … (redirected from …)* | A link led somewhere robots.txt rules out, so that page is skipped |
| *pictures on … blocked by robots.txt (first: …)* | With **Respect robots.txt** on, that site asks robots not to download some of its pictures, so they're skipped (counted as *pictures skipped*); shown once per site |
| *robots.txt rules out some of what a page asks for once Load more is pressed …* | With **Respect robots.txt** on, the site asks robots not to fetch the data behind its button, so those pictures are not loaded; shown once per search |
| *could not save …* | That match couldn't be written to disk (a path too long, or another program holding the file); the search carries on without it |
| *could not write matches.json* | The list of matches couldn't be saved, so this search may be missing from **Past searches** after a restart; its pictures are still in its folder |

</details>

## It's slow

About 1 to 2 seconds per picture is normal. A second NVIDIA card with at least about 12 GB doubles the speed. **Min size**
skips small pictures before they reach the model.

## No notification when a search ends

- The page must be open in a tab, and not the window you are working in.
- Windows can hide notifications: check **Do not disturb** (Focus Assist) and that your browser may notify, under
  **Settings ▸ System ▸ Notifications**.
- If the box is greyed out, the line under it says why. Blocked notifications are allowed again in the browser's settings
  for this site. They work only on the PC the app runs on, not from another device.

## Log files

They are in the app's folder under `logs\`:

| File | What's in it |
| --- | --- |
| `start_app.log` | Starting up, and any error that stopped it. This is what **Open log** shows |
| `llama-server-gpu<N>.log.err` | The model, one file per graphics card |
| `crawler-app.log` | The app itself |

`start_app.log` is written only when the app starts with the tray icon. With a console window, those lines appear in
that window instead.

Attach them when you [report a problem](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/issues).
