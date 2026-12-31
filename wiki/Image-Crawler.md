# RulZ Image Crawler

Tell it what pictures you want, in plain words ("women with red hair", "sunsets over the sea", "vintage cars"), and
point it at a **website** or a **folder on your PC**. It looks at every picture with an AI vision model that runs on
your own graphics card and keeps only the ones that match. Nothing is uploaded anywhere.

![Matches found in a folder of demo pictures](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/rulz-image-crawler/screenshots/01-matches.png)

## What it does

- **Websites:** opens the pages like a normal browser (scrolling so lazy pictures load), follows links on the same
  site up to the limits you set, and downloads the matching pictures, **full size** where it can find the original.
- **Folders:** checks the pictures in a folder (and its subfolders, if you like) and **copies** the matches into a
  new folder. Your own folder is never changed.
- **A checklist you can read:** your description is turned into a short checklist (what must be in the picture,
  what to reject). You can edit it before starting.
- **Confidence for every match**, a slider to hide the less certain ones, and **Download shown as zip**.
- **Past searches** are kept, so you can reopen any earlier run.
- **Several things at once:** look for up to 8 descriptions in one search
  ([how](Image-Crawler-Searches-and-Settings#several-descriptions)).
- **Saved checklists:** keep a checklist you have tuned and use it again
  ([how](Image-Crawler-Searches-and-Settings#saved-checklists)).
- **Test on 20 pictures:** see what your descriptions make of the first 20 pictures before you start
  ([how](Image-Crawler-Searches-and-Settings#test-on-20-pictures)).
- **Near-duplicates:** skips resized or re-saved copies of the same picture
  ([how](Image-Crawler-Searches-and-Settings#near-duplicates)).
- **Press Load more:** collects from galleries that show more pictures at the press of a button
  ([how](Image-Crawler-Searches-and-Settings#press-load-more)).
- **Link patterns:** choose which links a website search follows
  ([how](Image-Crawler-Searches-and-Settings#link-patterns)).
- **Sign-ins:** search a site that shows its pictures only to members
  ([how, and the limits](Image-Crawler-Searches-and-Settings#sites-that-need-a-sign-in)).
- **Search queue:** line up several searches to run one after another
  ([how](Image-Crawler-Results-and-Past-Searches#search-queue)).
- **Run again, new images only:** skips the pictures an earlier search already saw
  ([how](Image-Crawler-Results-and-Past-Searches#run-again-new-images-only)).
- **Review and teach:** mark what the model got right or wrong and let it suggest a tighter checklist
  ([how](Image-Crawler-Results-and-Past-Searches#review-and-teach)).
- **Export as training dataset:** the pictures with a caption for each
  ([how](Image-Crawler-Results-and-Past-Searches#export-as-training-dataset)).
- **Send to Image Preparer:** opens a search's pictures in RulZ Image Preparer
  ([how](Settings-and-Launcher-Updates#send-to)).
- **Uses every NVIDIA card** that has room for the model, so two cards check pictures about twice as fast.

## Start here

| If you want to… | Read |
| --- | --- |
| Install it | [Installation](Image-Crawler-Installation) |
| Run your first search | [Quick Start](Image-Crawler-Quick-Start) |
| Understand the checklist, confidence and every setting | [Searches and Settings](Image-Crawler-Searches-and-Settings) |
| Find, filter and download what it saved | [Results and Past Searches](Image-Crawler-Results-and-Past-Searches) |
| Fix a problem | [Troubleshooting](Image-Crawler-Troubleshooting) |

## Requirements

- Windows 10 or 11
- An **NVIDIA graphics card with at least about 12 GB of memory** (the model uses about 11.5 GB)
- About **11 GB of free disk space** (the model alone is 9.7 GB)
- Python 3.11 or newer: the launcher installs it for you if it's missing

## Links

- Source code: <https://github.com/speedyrulz/RulZ-AI-Tools-Suite/tree/main/apps/rulz-image-crawler>
- Full technical README: [README](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/rulz-image-crawler/README.md#readme)
- Report a bug or request a feature: [Issues](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/issues)
- License: MIT. The RulZ name and logo are excluded from it (see [LOGO-NOTICE](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/rulz-image-crawler/LOGO-NOTICE.md)).

## What's new

| Version | What changed |
| --- | --- |
| 1.22.6 | **Small fixes to the screens.** Long folder paths wrap between folder names instead of in the middle of one. The empty band in the website options is gone. |
| 1.22.5 | **Fixes from an audit of the screens.** **Remove** and **Generate checklist** ask before they drop a checklist you edited, and the export window keeps what you typed. A note explains why the settings are locked after a search, with a **New search** button. An export of one search lists the pictures it left out and why. The keyboard stays where you are after buttons such as **Suggest** and **Start export**. Confidence is shown as 0 to 1 everywhere, and status words are easier to read in the light theme. |
| 1.22.4 | **Speed fixes from an audit.** **Review** of a search with thousands of pictures opens more than twice as fast. The page opens without waiting until Chromium has started; a website search still waits for it. |
| 1.22.3 | **Speed fixes from an audit.** **Review** opens faster after a search, because it shows the thumbnails that are already on the page: before, 40 photos of 12 megapixels took 1.9 s of processor time again (measured on a Linux server's processor). A past search opened again after a reload does not make its thumbnails again either. The confidence slider follows the mouse better in searches with many matches. |

<details>
<summary>Versions 1.17.5 to 1.22.2</summary>

| Version | What changed |
| --- | --- |
| 1.22.2 | **Fixes from an audit of the screens.** Used with the keyboard, the page keeps your place when you start, pause or finish a search, mark a picture right or wrong, or cancel a question about a saved checklist, and Esc closes those questions. When the app itself has stopped, the message says how to start the app instead of showing the command for the model. |
| 1.22.1 | **Fixes from an audit.** Pages with **Press Load more** are read about a third faster and no longer freeze the app. The app now opens when Chromium can't be started, and says so only for a website search. A search whose Chromium stops halfway ends as **Failed** with a clear message instead of **Done** with most pictures missing. **Download zip** works for pictures with very old file dates. The app also starts faster on Windows. |
| 1.22.0 | **Galleries with a Load more button.** Tick the new **Press Load more and collect while scrolling** box and a website search presses buttons such as "Load more" or "Show more photos", up to 20 times a page, and keeps what appears, also on pages that drop the pictures you have scrolled past. It is off by default and never used with a saved sign-in. Two workflow searches started at the same moment can no longer end up on the same model server. |
| 1.21.0 | **Know sooner.** **Test on 20 pictures** tries your descriptions on the first 20 pictures and shows the answer for every one, yes or no, with the confidence and the reason. Nothing is saved, and changing a confidence shows at once what would be kept. Searches now show how far they are: a folder scan or re-check has a progress bar and the time left, a website search gets them once its pages are read. Tick **Notify me when a search ends or pauses by itself** for a browser notification. |
| 1.20.0 | **No repeats across searches.** Tick **Skip pictures already saved by past searches** and a new search leaves out every picture an earlier search already saved, whatever that search was for. A counter shows how many, with a link to each copy you already have; a larger copy than yours is still checked. Under **Past searches**, tick two or more searches and press **Export selected as one dataset** for one training dataset with each picture in it once, the largest copy. Both exports can also save a file that lists where each picture came from. |
| 1.19.0 | **Tidy up a finished search.** **Remove** takes a wrong match out of the results: the count, the zip, the training export, **Send to Image Preparer** and a re-check all leave it out. The picture stays on your PC and **Restore** brings it back. **Sort by** orders the matches by confidence, size and more. Once you have marked at least 3 pictures Right and 3 Wrong, Review shows how well the search's confidence did and suggests a better one. |
| 1.18.0 | **Finds more pictures.** With **Get full-size originals** on, a website search now also takes picture files behind a plain text link such as "Download", the full-size file a background-picture tile links to, and the large versions that zoom and pop-up viewers keep in the page. New **Follow Next page links** box (ticked for new searches): galleries with a Next button are read on up to **Max pages**, whatever **Max link depth** says, taking turns with the other links. Searches you made or queued before keep it off. |
| 1.17.9 | **Fixes from an audit.** One odd page can no longer end a whole website search. Windows a site opens by itself (ad popups) are blocked or closed at once instead of piling up in memory. If the browser's helper program stops, the next search starts it again, so the app needs no restart. An output folder that cannot be used (an unplugged drive, for example) gives a message instead of a search that never starts. Your **Right** and **Wrong** marks are no longer lost when another program holds their file for a moment. A damaged answer store is replaced while the app runs. Messages are clearer when the queue file cannot be read, a folder cannot be opened or the drive is full during the model download, and an emoji in a long description no longer gives "HTTP 500". Another website can no longer show the app inside its own page. |
| 1.17.8 | **Less graphics memory.** The program that runs the model now reserves graphics memory only for the picture size the app really sends: about 260 MB less per card, measured on an RTX 3090. Same yes/no answers and the same speed. |
| 1.17.7 | **Lighter on memory, from an audit.** Same results. The cards of a search with large JPEG photos show small previews, so the browser tab needs about half the memory (80 photos of 12 MP: about 510 MB instead of 1,040 MB); a click and **Download** still give the original. Very large PNG and WebP pictures are no longer all unpacked at the same moment, and looking for near-duplicates and the training export need up to 45% less memory for them. Downloading a zip, saving a search with thousands of matches and opening many big past searches one after another take much less memory too. |
| 1.17.6 | **Searches with two or more descriptions are a little faster.** The model now answers all questions about a picture while it still has that picture in memory, so it reads each picture about once instead of about twice. Measured on an RTX 3090: 7 to 10% more pictures per minute with two or three descriptions, with the same yes/no answers. A search with one description is as fast as before. |
| 1.17.5 | **Faster searches, from an audit.** Same results. A picture host that is slow, down or asks for a pause no longer holds up the pictures of all other hosts. Folder searches and re-checks look for near-duplicates in several pictures at once: a folder of PNG or WebP pictures that was searched before is done about three times sooner. With **Respect robots.txt** on, the hosts of a page's pictures are asked at the same time. Searches with thousands of matches open, scroll and switch tabs faster, and a zip of many small pictures downloads several times faster. |

</details>

<details>
<summary>Older versions</summary>

| Version | What changed |
| --- | --- |
| 1.17.4 | **Quit really ends everything.** Quit in the tray icon menu now also ends a program that the app started while it was shutting down. Before, such a program could stay running after the app was gone. |
| 1.17.3 | **Faster, and lighter on memory, from an audit.** Same results with less repeated work. With several descriptions, each picture is prepared once instead of once per description. Pages that repeat one background hundreds of times are read without copying it each time. Saving stays quick in searches with thousands of matches, and big past searches, their Review tab and the training export's estimate open sooner. A finished search and a finished sign-in no longer hold on to memory. If one of two graphics cards' model servers hangs, the other one is no longer kept waiting. Starting the app from its console window while it is already running no longer loads the AI model first. |
| 1.17.2 | **Fixes from an audit.** Finding pictures: a page with a link inside an SVG drawing no longer ends the whole search; pages that move on by themselves (language start pages) are read; pictures whose addresses differ only in a part such as `?q=` or `?h=` are all found; a "not available" picture no longer takes the place of the page's own copy; the large version is taken from pages that also offer a phone version; more late-loading pictures are found. **Run again, new images only** now tries pictures again that failed to download or were still waiting when you cancelled, and gets past the first Max images files of a folder. **Sign-ins**: the sign-in window no longer opens extra tabs while you type, which could swallow letters of a password. **Dataset export**: GIF pictures become PNG so the trainer reads them, and a full disk stops the export with a message. `-Gpu 0,1` works from the start file, and a crash shows a message instead of a vanishing icon. After reloading the page, the crawl limits, robots.txt switch and link patterns come back too. Past searches lists every search, not only the newest 300. |
| 1.17.1 | **Starts behind a proxy again.** On a PC with an HTTP proxy set, the tray icon asked the proxy about this PC, took a free port for a taken one and did not start the app. It now asks this PC directly. A program on the port that is not a web server no longer stops the tray icon with an error. |
| 1.17.0 | **A workflow step without the window.** The workflows of the coming RulZ AI Studio can run a search in the background: on a website or in a folder, keeping only pictures that match your words (or all of them), up to the number you ask for. After a Stop, or when the PC was off, it carries on where it was and judges no picture twice. Picture types the next steps cannot read (GIF, AVIF, HEIC) are left out with a reason. It does not touch your searches, queue or history. Nothing changes in the app itself, and there is nothing new to use until the workflow screens come. |
| 1.16.1 | Testing without interrupting you, for Send to as well: when a coding agent tests the app, Send to Image Preparer says so, and the Preparer adds the pictures without coming in front of your work. |
| 1.16.0 | Testing without interrupting you: when a coding agent such as Claude starts the app to test it, it sets `RULZ_BACKGROUND=1`, and the app then opens no browser tab by itself. Started the usual way, nothing changes. |
| 1.15.1 | **Stop and Quit always close the tray icon.** If the icon's right-click menu was open while the app was stopping, the app ended but its tray icon stayed, the launcher kept saying it was still running, and every later Stop was ignored. The tray now closes its menu and then itself. |
| 1.15.0 | **Send to Image Preparer** on a finished search opens its kept pictures in RulZ Image Preparer. Needs launcher 1.44.0 or newer, which asks first; nothing is moved or copied. At most 20,000 pictures at once. See [Send to](Settings-and-Launcher-Updates#send-to) |
| 1.14.1 | With **Respect robots.txt** on, a picture address that redirects is checked at every step, so a redirect can't lead to a picture the site's robots.txt rules out; addresses written in unusual ways (such as `/open/../private/`) are checked as the address they really lead to |
| 1.14.0 | The launcher (1.39.0 or newer) can stop this app: **Stop** on its page in the launcher asks the tray icon to quit. If a job is running, or the app does not say whether one is, the tray asks first on its own Yes/No box (**No** keeps it running). **Quit** on the tray icon now also asks when it cannot tell whether a job is running. |
| 1.13.0 | **Export as training dataset** and **sites that need a sign-in.** A finished search can be exported as a training folder: each picture with a `.txt` caption written by the crawler's own model, an optional trigger word, size filter, resize and a square crop around the subject ([how](Image-Crawler-Results-and-Past-Searches#export-as-training-dataset)). **Sign-ins** lets you sign in to a site once in a real browser window and use that sign-in for later searches of the site, with a guard that keeps the crawl away from log out, delete and similar addresses ([how](Image-Crawler-Searches-and-Settings#sites-that-need-a-sign-in)) |
| 1.12.0 | **Review and teach**, **new images only** and a **search queue.** Pictures the model turned down but was unsure about are kept as near-misses; the new **Review** tab lets you mark matches and near-misses **Right** or **Wrong**, have the model **Suggest a tighter checklist** from your marks, **Re-check this run** with it, and **Export labels** ([how](Image-Crawler-Results-and-Past-Searches#review-and-teach)). Past searches get **Run again, new images only**, which skips pictures an earlier run already saw ([how](Image-Crawler-Results-and-Past-Searches#run-again-new-images-only)). **Add to queue** lines up several searches to run one after another ([how](Image-Crawler-Results-and-Past-Searches#search-queue)) |
| 1.11.1 | **Quit stops the app properly.** Tray **Quit** now asks the app to shut down on its own first and waits for it (up to 30 seconds) before it falls back to ending it by force, so the app can close its connections and clean up. A search that is still streaming results is closed within 5 seconds. Then it ends anything the app started that is still running. |
| 1.11.0 | **Several descriptions per search** and a **near-duplicate filter.** Click **Add another description** to look for up to 8 things in one search, each with its own checklist and confidence, and choose whether a picture is kept when **any** or **all** of them match ([how](Image-Crawler-Searches-and-Settings#several-descriptions)). Results get one chip per description, and the zip puts each description's pictures in its own folder. **Near-duplicates** (Off / Strict / Loose, Strict by default) skips resized or re-saved copies of a picture already checked, and keeps the largest copy ([how](Image-Crawler-Searches-and-Settings#near-duplicates)) |
| 1.10.0 | **Saved checklists** and **link patterns.** Save a description and its checklist under a name and use it again later without generating it, or rename or delete it ([how](Image-Crawler-Searches-and-Settings#saved-checklists)). Website searches get two new boxes, **Only follow links containing** and **Never follow links containing**, to keep a crawl to the pages you want ([how](Image-Crawler-Searches-and-Settings#link-patterns)); progress shows how many links were filtered out |
| 1.9.0 | **Tray icon instead of a console window.** The app now runs with an icon in the system tray (notification area) instead of a console window on the taskbar. Right-click the icon for **Open in browser**, **Open log** and **Quit**; Quit asks first while a search or folder scan is still going, then stops the app and the model servers it started (a model server that was already running before you launched is left running). Starting it a second time opens the browser instead of a second copy. Output goes to a log file in the app's `logs` folder. The launcher's **Show console window** switch (or `--console`) brings the console back. An install made before this version keeps the console until its next update. |
| 1.8.0 | **Respect robots.txt** now covers pictures too: a picture the site's robots.txt rules out isn't downloaded (a ruled-out full-size original falls back to the page's own copy), shown as *pictures skipped (robots.txt)*, and **Problems** names each such site once |
| 1.7.0 | Security updates: the Update button now installs newer, fixed versions of Pillow (picture reading), Starlette and h11 (the app's web server parts); SVG drawings (logos, icons) are skipped instead of showing as download errors; a site's robots.txt rules are matched the way the robots.txt standard says (the most specific rule wins), and a huge or hostile robots.txt can no longer slow the search down; palette and black-and-white pictures are judged in colour as they look (such pictures are checked once more after updating); the model download checks each file against the checksum Hugging Face gives for it; a damaged answer store is set aside and started fresh instead of stopping the app; a stuck browser tab no longer holds up a search; Resume pressed twice no longer shows a false "model server down" error; the checklist box is locked while **Generate** writes it |
| 1.6.1 | Starting the same search twice (say, after reloading the page while it starts) is refused instead of running it twice; pictures waiting for the model are kept to 512 MB of memory in total; the saved model answers are kept to about 250 MB, oldest removed first; the separate detection service (`image-detection`) only answers programs on this PC, like the app itself |
| 1.6.0 | Folder scans read several pictures ahead, so scanning a folder again is faster; a picture whose file name ends in half an emoji no longer leaves a search stuck at "Running"; with two graphics cards running different models, each answer is remembered for the model that gave it; Cancel and closing the app no longer hang on a stuck browser; one damaged past search no longer empties **Past searches**; the page says when it loses the connection to the app |
| 1.5.0 | New look: the same dark and light colours, fonts, buttons and keyboard focus outline as the launcher. The app has its own icon, a globe with a magnifier. |
| 1.4.0 | Links that redirect to another site (or out of **Stay in this folder**) are skipped instead of crawled; a robots.txt with an accented comment no longer stops the search; reloading the page brings a running search back with its controls; **Problems** show as they happen; zip downloads start at once (the zip is made while it downloads); a full disk pauses the search instead of ending it; 16-bit grey pictures are no longer judged as almost white; a graphics card that stops answering is skipped and its picture tried on another; the start window copes with odd `nvidia-smi` output and refuses a port taken by another program |
| 1.3.0 | Keeps AVIF pictures, which were thrown away before; one huge picture no longer stops the whole search; matches appear one at a time as they're checked; past searches with many matches open quickly; zip downloads no longer clash or leave copies on disk; waits when a site says "too many requests"; Pause pressed while starting now works; only pages from this PC can use the app |
| 1.2.0 | New **Stay in this folder** option keeps a website search inside the folder you started in and below |
| 1.1.1 | **Respect robots.txt** starts off; tick it to follow a site's robots.txt |
| 1.1.0 | Uses about 1.8 GB less graphics memory per card (cards with 12 GB now qualify); pictures are shrunk while they load and ones already checked aren't decoded again; pages load faster |
| 1.0.0 | First release in the RulZ AI Tools Suite: the launcher installs, updates and starts it |

</details>
