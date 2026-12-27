# Quick Start

## 1. Start it

1. Click **Launch** in the launcher (or the *RulZ Image Crawler* shortcut). An icon appears in the system tray
   (notification area).
2. Wait while the app loads the AI model onto your graphics card (10 to 20 seconds). Then the app opens in your web
   browser at <http://127.0.0.1:8000>.
3. Look for **Model ready** under the title (or **Model ready on 2 of 2 GPUs** with two cards): it's ready to go.

The button at the top right switches between dark and light mode.

**Keep the app running while you use it.**

- **To stop it:** right-click the tray icon and choose **Quit**. It asks first while a search or folder scan is still
  going. Then it stops the app and the model servers it started, and frees your graphics card.
- **Starting it again** while it runs just opens the browser.
- **Console window:** to see the output in a console window instead, turn on **Show console window** in the launcher,
  or start the app with `--console`.

## 2. Say what to look for

Under **1. What to look for**, pick:

- **A website**, and type its address (for example `https://example.com/gallery`; `https://` is added if you leave
  it out), or
- **A folder on this PC**, and type its path or click **Browse…**. **Include subfolders** is ticked at first, so it
  looks inside the folders within it too; untick it to check only that folder.

Then describe the pictures to keep, the way you'd tell a friend: *women with red hair*, *dogs playing in snow*,
*mountains at sunset*. Click **Generate checklist**.

## 3. Check the checklist

The model turns your description into a checklist in four parts:

- **SUBJECT**: who or what the picture is about
- **REQUIRE**: what must be visible
- **EXCLUDE**: near-misses to reject (for example *drawings*)
- **FALSE IF**: when to say no

![The checklist the model wrote](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/rulz-image-crawler/screenshots/02-checklist.png)

Read it and change anything you don't agree with; it's just text. Adding things to EXCLUDE is the quickest way to
stop wrong matches. Happy with it? **Save checklist** keeps it for next time
([saved checklists](Image-Crawler-Searches-and-Settings#saved-checklists)). Leave the other settings as they are for your first search
([what they do](Image-Crawler-Searches-and-Settings)).

## 4. Start

Not sure about the checklist? **Test on 20 pictures** shows the answer for the first 20 pictures and saves nothing
([how](Image-Crawler-Searches-and-Settings#test-on-20-pictures)).

Click **Crawl and download** (website) or **Scan and copy matches** (folder). Matches appear as they're found, each with
how sure the model is. You can **Pause**, **Resume** or **Cancel** at any time. Expect about 1 to 2 seconds per
new picture; pictures it has checked before are instant.

When it's done, see [Results and Past Searches](Image-Crawler-Results-and-Past-Searches) for the slider, the zip
download and where the files are.

> Only download pictures from sites that allow it, and respect the owners' rights to their pictures.
