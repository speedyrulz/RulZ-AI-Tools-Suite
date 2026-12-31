# RulZ Image Organizer

**RulZ Image Organizer** is a free Windows app that works like the People view in Google Photos. Point it at your photo folders and it finds every face, groups the same person together, and lets you search by who is in a photo, their **expression**, which way they're **facing**, and their **pose**.

Everything runs on your own PC. Your photos and face data never leave your computer, and your files are never changed. They are only copied, moved or sent to the Recycle Bin when you ask. The optional [[AI tagging and search|Image-Organizer-AI-Tagging-and-Search]] sends photos only to an AI server you choose, and only after you turn it on.

![People page with named and unnamed groups](images/image-organizer/people-dark.jpg)

## Start here

| I want to... | Read |
| --- | --- |
| Install the app and add my photos | [[Getting Started|Image-Organizer-Getting-Started]] |
| Understand scanning and my folders | [[Library and Scanning|Image-Organizer-Library-and-Scanning]] |
| Copy or move photos to a folder on my PC | [[Library and Scanning|Image-Organizer-Library-and-Scanning#copy-or-move-photos-to-a-folder]] |
| Name people, merge groups, fix mistakes | [[People and Corrections|Image-Organizer-People-and-Corrections]] |
| Find photos by person, smile, direction, pose or date | [[Search and Filters|Image-Organizer-Search-and-Filters]] |
| Correct a wrong date | [[Photo Viewer|Image-Organizer-Photo-Viewer#change-the-date]] |
| Add birthdays and search by age | [[People and Corrections|Image-Organizer-People-and-Corrections#birthdays-and-ages]] |
| Mark favourites, make albums, see photos from this day | [[Favourites and Albums|Image-Organizer-Favourites-and-Albums]] |
| See and search photos by where they were taken | [[Places|Image-Organizer-Places]] |
| Play videos and find the people in them | [[Videos|Image-Organizer-Videos]] |
| Back up your names and albums, or restore them | [[Backup and Restore|Image-Organizer-Backup-and-Restore]] |
| Find a folder that moved | [[Library and Scanning|Image-Organizer-Library-and-Scanning#a-folder-moved]] |
| Find and remove duplicate photos | [[Duplicates|Image-Organizer-Duplicates]] |
| Undo a change with Ctrl+Z | [[Undo|Image-Organizer-Undo]] |
| Export a person for LoRA training or a family tree, or share names with other photo programs | [[Exports and Sidecars|Image-Organizer-Exports-and-Sidecars]] |
| Tag photos with an AI model, or look for things like "red sweater" | [[AI Tagging and Search|Image-Organizer-AI-Tagging-and-Search]] |
| Use the full-size viewer, zoom, tag a missed face | [[Photo Viewer|Image-Organizer-Photo-Viewer]] |
| Play photos as a slideshow | [[Photo Viewer|Image-Organizer-Photo-Viewer#slideshow]] |
| Switch between dark and light | [[Appearance|Image-Organizer-Appearance]] |
| Fix a problem or answer a question | [[FAQ and Troubleshooting|Image-Organizer-FAQ-and-Troubleshooting]] |
| Build it from source, or see how it works | [[How It Works|Image-Organizer-How-It-Works]] |

## Highlights

- **Automatic people groups** that you name, merge and correct. Your corrections are never undone by later scans.
- **Backup:** save your names, albums, favourites, tags and face pictures in one file, and restore it. Your photos are not in it. See [[Backup and Restore|Image-Organizer-Backup-and-Restore]].
- **Search like you talk:** `Mom smiling, Dad`, `facing left`, `standing`, `June 2019`, `on this day`.
- **Dates and ages:** correct wrong dates, add birthdays and search `Mom age 3`. Your files are not changed.
- **Favourites and albums:** mark photos with a heart, collect photos in your own albums, and see **On this day** on the Photos page. See [[Favourites and Albums|Image-Organizer-Favourites-and-Albums]].
- **Places:** browse your photos by country and town, or search `Mom in Paris 2019`. It works offline from the GPS position in your photos. See [[Places|Image-Organizer-Places]].
- **Videos:** your home videos show with your photos, and RulZ finds the people in them. Click a face to go to that moment. See [[Videos|Image-Organizer-Videos]].
- **Duplicates:** find identical and look-alike photos and send the extra ones to the Recycle Bin. Your albums and favourites move to the photo that stays. See [[Duplicates|Image-Organizer-Duplicates]].
- **Exports:** one person's photos as a LoRA training set or a family-tree folder, and names as XMP sidecars for other photo programs. Face names those programs stored can be imported. See [[Exports and Sidecars|Image-Organizer-Exports-and-Sidecars]].
- **Optional AI tagging and Look for:** a vision model (Ollama, LM Studio, or the Training Captioner's server) lists what is in each photo and answers "is there a red sweater?"; results are kept and searchable.
- **Handles big libraries:** tens of thousands of photos, with thumbnails cached on disk.
- **Formats:** JPG, PNG, WebP, BMP, GIF, TIFF and HEIC (iPhone), and the usual video types (MP4, MOV, MKV, AVI, WebM, MTS and more).
- **Dark (black and red) or light**, remembered between runs.
- **Open source** under the MIT License.

## Recent versions

| Version | What changed |
| --- | --- |
| 2.11.6 | **Small fixes to the screens.** Counts of one are worded correctly ("1 person", "1 photo"). In the photo viewer a date too long for one line is written short; point at it to see it in full. |
| 2.11.5 | **Fixes from an audit of the screens.** People, Albums and Photos put the keyboard on the grid when you open them, and Esc or Alt+Left goes back from a person, an album, a place, Unsorted faces or Duplicates. Long names, folder paths and dialog text are no longer cut off. A photo that can't be opened says why in plain words. Red text is easier to read, face suggestions say what their number means, and more buttons have names for screen readers. |
| 2.11.4 | **Speed fixes from an audit.** Writing XMP sidecars for a folder of 3,000 photos takes 1.1 s of processor time instead of 6 s. During a long scan of a big library, most grouping passes look only at the new faces: 1.2 s instead of 32 s with 130,000 faces. The last pass still looks at all of them. **Who is this?** opens quickly with thousands of people, **Review suggestions** no longer freezes the window, and the Photos page refreshes with less work. (Measured on a Linux server's processor.) |
| 2.11.3 | **Speed fixes from an audit.** Splitting a person with thousands of faces takes about a third less time when the PC is not busy with something else, and exporting a training set takes about half the time. |

<details>
<summary>Versions 2.5.0 to 2.11.2</summary>

| Version | What changed |
| --- | --- |
| 2.11.2 | **Fixes from an audit of the screens.** In questions with a red button, **Cancel** is now the default, so Enter no longer confirms by accident. |
| 2.11.1 | **Fixes from an audit.** One file with a broken character in its name no longer stops the scan of every folder: only that file is left out, and the scan names it. **Pause** and closing work at once while faces are grouped, and typing and scrolling hitch less meanwhile. AI tagging stops after 5 photos when the server refuses every one (wrong model name or key, model too big), and shows why. |
| 2.11.0 | **Import names**: take over the face names that Lightroom, digiKam, Windows Live Photo Gallery and Picasa stored with your photos. RulZ matches them to the faces it found, shows you a list first, and only reads those files. Your own choices are not changed, and **Ctrl+Z** undoes the whole import. As with every update, the undo list is cleared. See [[Exports and Sidecars|Image-Organizer-Exports-and-Sidecars#import-names]]. |
| 2.10.0 | **Dates and ages**: **Change date...** says when a photo or video was really taken: a day, a month, only the year, or a shift for a wrong camera clock. Your files are not changed. Give named people a **birthday** to see how old they were, and search `Mom age 3`. After the update RulZ reads the date in every file once more. As with every update, the undo list is cleared. See [[Photo Viewer|Image-Organizer-Photo-Viewer#change-the-date]] and [[People and Corrections|Image-Organizer-People-and-Corrections#birthdays-and-ages]]. |
| 2.9.0 | **People cleanup**: a **Same person?** card asks about people who look alike. **Least alike first** shows likely wrong faces at the top. **Split...** takes a second person out of a group. **Unsorted faces** lets you name or dismiss many faces at once, and take back "not a face". As with every update, the undo list is cleared. See [[People and Corrections|Image-Organizer-People-and-Corrections]]. |
| 2.8.0 | **Zoom**: the mouse wheel, `+` / `-` and a double click zoom into a photo in the viewer (not videos). **Slideshow**: play what a page shows, or your selected photos, full screen; videos are skipped unless you switch them on. **Full screen**: `F11`. RulZ no longer freezes in a rare case while it reads thumbnails. See [[Photo Viewer|Image-Organizer-Photo-Viewer#zoom]]. |
| 2.7.0 | **Backup**: a new card on the Library page saves your names, albums, favourites, tags and face pictures in one file, by hand or every week, and restores it. Your photos are not in it. **Find folder...** keeps your work when a folder moved to another drive letter, a new drive or a new name. **Missing photos**: when very many files of a folder are gone, a scan keeps them and asks before it removes them. A **damaged library** found at start can be restored from a backup right there. See [[Backup and Restore|Image-Organizer-Backup-and-Restore]] and [[Library and Scanning|Image-Organizer-Library-and-Scanning#a-folder-moved]]. |
| 2.6.0 | Fixes from a stability and security audit, listed under [What 2.6.0 fixes](#what-260-fixes). |
| 2.5.6 | Less memory, with the same results. **Scanning** shares the big face models between its threads, and big PNG, TIFF and other see-through, greyscale or turned pictures need less memory to open. **Grouping faces** and **exporting** full-size photos need less too. The face models are let go of two minutes after you last drew a box, and minimizing the window frees most of the thumbnails. **AI with the Training Captioner's server**: RulZ waits when the Captioner is still loading its model instead of loading a second copy onto the graphics card, and its own server closes when you switch AI off or to another server. |
| 2.5.5 | The photo viewer opens many large JPEGs faster, such as 24 megapixel photos. How faces and look-alikes are found stays the same. |
| 2.5.4 | Faster on big libraries, from a second audit. **Starting**: the window no longer freezes for about a second when the scan at start finds nothing new, and it opens a little sooner. **Scrolling** the photo and people grids draws only what comes into view. **Naming or correcting a person** no longer makes the Photos page read the whole library again. Searches, opening a place, **Find duplicates**, **Not duplicates** and writing **XMP sidecars** in big folders are faster too. |
| 2.5.3 | Less waiting on big libraries, from an audit. **Starting and rescanning**: faces are no longer compared all over again when nothing has changed since the last scan. **Photos page**: searching, marking a favourite, adding to an album and AI results coming in no longer read the whole library each time. **Find duplicates** compares look-alikes much faster. **Look for** with several things prepares each photo once, and the next photo gets ready while the AI server is still busy. **Memory**: menus and some windows are let go of when they close. Holding an arrow key in the viewer keeps up in group photos; the People list now appears together with the photo. |
| 2.5.2 | A photo that has no thumbnail yet is no longer skipped when you move it to the Recycle Bin while RulZ is drawing it. |
| 2.5.1 | **Show in folder** opens the right folder when a folder or file name has a comma in it, such as `Paris,2019`. |
| 2.5.0 | **Apply and regroup** keeps unnamed groups you merged together. Groups merged before 2.5.0 are not recognised: merge them once more if a regroup splits them, or give them a name. See [[People and Corrections|Image-Organizer-People-and-Corrections]]. |

</details>

### What 2.6.0 fixes

Damaged files, full disks and mistyped settings now give a clear message instead of a silent failure, and your AI key stays with its own server.

<details>
<summary>All the fixes</summary>

**Library and scanning**

- RulZ no longer scans its own thumbnails when its data folder is inside a library folder.
- PNG files with very long texts in them (AI prompts and workflows) open. Ones rejected before are tried once more.
- A damaged library file or settings file no longer stops RulZ from starting without a word.
- A lock file left behind by a power cut, or from before the PC was renamed, no longer keeps RulZ closed.
- A change that can't be saved because the drive is full or read-only says so.
- **Not duplicates** also holds when a photo has an identical copy.

**Search**

- `june 2018-2019` works, and so do earlier Look for texts with a comma or a date in them.
- Album and place names with a comma can be completed.

**Exports and sidecars**

- Exported pictures and thumbnails no longer carry a comment that was inside the original.
- A person named like a Windows device (`Con`, `Aux`) can be exported.
- A sidecar is no longer mistaken for another program's after a failed save.

**AI**

- The API key is no longer passed on to another server, shown in RulZ's messages or written to the log when it is in the extra llama-server options.
- A refusal ("I'm sorry, I can't help with that") is no longer saved as tags.
- Mistyped addresses and errors from the server are explained.
- Extra llama-server options are read the same way as in the Training Captioner.

**Windows and menus**

- Names with `&` or HTML in them show as you typed them.
- **Open with default app** says so when the file is gone, and **Show in folder** when its folder is gone too.

</details>

<details>
<summary>Older versions</summary>

| Version | What changed |
| --- | --- |
| 2.4.0 | Fixes from an audit. **Scanning**: renaming photos onto each other's names (renumbering, or swapping two names) keeps favourites, albums and names with the right photo. A full disk or a brief network error no longer marks a good photo as unreadable, and photos with damaged EXIF are read; ones rejected before are tried once more. Rotated TIFFs, HEICs with several pictures and camcorder videos show in the right shape. **People**: **Apply and regroup** leaves hidden groups hidden, a box you draw never takes the face next to it, names match in any language whatever their case (`élodie`, `Élodie`), and **Merge with...** names the person that is really kept. **Search**: `Mom from 2019`, `Frankfurt (Oder)`, `"red sweater" and "blue hat"` and `Mad Max smiling` work. **AI**: the server settings are saved as you type, a mistyped address no longer keeps RulZ from starting, and a job that failed stops sending photos. **Copy, move and export**: a protected folder gives a message instead of hanging, moves work into a folder that is a link to another disk, and very long file names fit. Selections no longer carry over to the next album or person, **Pause** keeps an export you already confirmed, and jumping in a video that is still loading works. |
| 2.3.0 | **Select photos on a person's page**: the Photos and Timeline tabs now let you pick several photos and copy them, favourite them, add them to an album or delete them. **Move to Recycle Bin...** is new there and on the Photos page. See [[People and Corrections|Image-Organizer-People-and-Corrections#select-photos-of-a-person]]. **Drag photos out**: drag one photo, or all selected ones, into Explorer, a chat or another app to copy them there. |
| 2.2.0 | The **Filters** panel on the Photos page has a new **People** row. **No people** shows only photos without anyone in them. **Leave out person...** hides every photo of the people you pick, whatever else you search for. See [[Search and Filters|Image-Organizer-Search-and-Filters#people]]. |
| 2.1.1 | Testing without interrupting you, for Send to as well: when a coding agent tests the app, Send to Image Preparer says so, and the Preparer adds the photos without coming in front of your work. |
| 2.1.0 | Testing without interrupting you: when a coding agent such as Claude starts the app to test it, it sets `RULZ_BACKGROUND=1`, and the window then opens minimized on the taskbar without taking the keyboard focus. Started the usual way, nothing changes. |
| 2.0.1 | The export windows and **Copy to folder** open at once when the folder used last is on a network drive that doesn't answer, and pressing Export no longer freezes the app. While a folder is checked you can wait, choose another one or cancel. |
| 2.0.0 | **Videos**: the videos in your library folders show with your photos and play in the viewer. RulZ finds the people in them; click a face to go to that moment. The search word `videos` finds only videos. Finding people in videos runs after your photos and takes a while the first time; **Find people in videos** on the Library page turns it off. Going back to 1.14.0 takes the videos, and the names given in them, out of the library. See [[Videos|Image-Organizer-Videos]]. |
| 1.14.0 | **Places**: a new page in the sidebar shows your photos by country and town, from the GPS position saved in them. Search by town, state or country (`Paris`, `Mom smiling in Paris 2019`), or with `place:Florence` when a person has the same name. The viewer names the place of a photo. It all works offline. `Ctrl+4` now opens Places and `Ctrl+5` opens Library. See [[Places|Image-Organizer-Places]]. |
| 1.13.1 | Calmer colours: the folder icons on the Library page, the expression and pose line under a face in the viewer, and **Add a name** are no longer red. |
| 1.13.0 | **Find duplicates...** on the Library page finds identical files and photos that look alike, and sends the ones you tick to the Recycle Bin. Favourites and albums move to the photo that stays, and for identical files names do too. Every photo is checked before and after it goes. **Photo dates from 1800 to 1900** now count, also in the search box. Photos added before 1.13.0 are read once more in the background for this. See [[Duplicates|Image-Organizer-Duplicates]]. |
| 1.12.0 | **Send to Image Preparer** for the selected photos on the Photos page, and for the folder after **Export training set**. Needs launcher 1.44.0 or newer, which asks first; nothing is moved or copied. Missing files and files on a network path are left out, and the message says how many. See [Send to](Settings-and-Launcher-Updates#send-to). |
| 1.11.0 | **Export training set...** saves one person's faces as 1024-pixel pictures for LoRA training, with an optional `.txt` each. **Export for family tree...** copies one person's photos with a portrait and a `photos.csv`. **Write XMP sidecars** puts names, face positions and favourites in `.xmp` files next to your photos for other photo programs, only when you ask. **Copy to folder...** gives a photo another name if a sidecar with its name is already there, and doesn't move a photo that changed since the last scan into a library folder. See [[Exports and Sidecars|Image-Organizer-Exports-and-Sidecars]]. |
| 1.10.0 | **Undo**: `Ctrl+Z` and the **Undo** button at the bottom of the sidebar undo your changes to people, faces, favourites and albums, up to the last 50, even after a restart. The first start updates an older library once and keeps a copy of it as it was (`library-before-1.10.0.db`). A library can be open in one RulZ at a time. See [[Undo|Image-Organizer-Undo]]. |
| 1.9.0 | **Date search**: `2019`, `2010-2014`, `june`, `June 2019`, `Mom 2010-2014` and `on this day`; see [[Search and Filters|Image-Organizer-Search-and-Filters#dates]]. **Favourites**: the heart button in the viewer (or `H`), **Favourite** in the selection bar, and the search word `favourites`. **Albums**: a new page in the sidebar for your own collections, with **Add to album...** everywhere you pick photos and `album:Name` in the search box. An **On this day** card on the Photos page shows photos taken on today's date in earlier years. A person's page gets **Often with** and a **Timeline** tab. `Ctrl+3` now opens Albums and `Ctrl+4` opens Library. See [[Favourites and Albums|Image-Organizer-Favourites-and-Albums]] and [[People and Corrections|Image-Organizer-People-and-Corrections#a-persons-page]]. |
| 1.8.0 | **Copy to folder...**: select photos on the Photos page and copy them to a folder on your PC, or untick **Keep the originals where they are** to move them. Nothing is overwritten (a taken name becomes `photo (2).jpg`). A move into a library folder keeps names, faces and AI tags; a move to another drive removes the original only after the copy reads back identical. See [[Library and Scanning|Image-Organizer-Library-and-Scanning#copy-or-move-photos-to-a-folder]]. |
| 1.7.0 | Fixes from an audit. A photo that can't be opened during a scan (a drive or share that went away) is tried again on the next scan instead of being counted as having no faces, and the scan says how many are waiting. Overlapping people are detected correctly again. The photo grids work from the keyboard (arrow keys, Home/End, Page Up/Down, Enter, Space, Shift+arrows, Menu key). Repeated searches on big libraries show at once; the viewer, Library page and AI panel no longer freeze the window while they work. **Merge with...** asks first and says which name is kept. AI answers like "yes, maybe" count as unclear. |
| 1.6.0 | New look: the same dark and light colours, fonts, buttons and keyboard focus outline as the launcher. The app has its own icon, a scanned face. |
| 1.5.0 | Optional [[AI tagging and search|Image-Organizer-AI-Tagging-and-Search]]: tag photos with a vision model and **Look for** anything you type (`red sweater`) in one, several or all photos, with answers kept for later and found by the search box. Use your own OpenAI-compatible server (Ollama by default) or the Rulz Training Captioner's server settings. The built-in prompts can be changed under **Advanced...**, behind a warning. |
| 1.4.0 | Your face tags are kept when a photo's file date changes, when another program writes a rating or tags into it, when a folder can't be read during a scan, when duplicate copies are moved, and on faces you tag before the scan reaches a photo; a "No" given while a scan is grouping is kept. Grouping is about 4-5 times faster on big libraries; the timeline builds faster; removing a folder runs in the background; thumbnails update after a photo is edited; the viewer's arrow keys keep working after clicking the info panel. |
| 1.3.0 | Scanning no longer locks the library (no more "database is locked"); faces are found on several threads; the photo viewer loads in the background; thumbnails load the ones you're looking at first; 16-bit images no longer turn white; closing during a scan finishes cleanly. |
| 1.2.0 | Light mode. Switch with the button at the bottom of the sidebar, in **Library ▸ Appearance** or with `Ctrl+Shift+L`; the first launch asks **Choose your look**. Your preferences (look and window size) moved into `settings.ini` in the data folder. |

</details>

## Links

- [Download](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases?q=image-organizer) (the release marked *Latest* on GitHub is the launcher)
- [Source code](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/tree/main/apps/RulZ-Image-Organizer)
- [Report a problem](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/issues)

<sub>The screenshots in this wiki show drawn people and generated landscapes, not real photos. See [[Credits|Image-Organizer-Credits]].</sub>
