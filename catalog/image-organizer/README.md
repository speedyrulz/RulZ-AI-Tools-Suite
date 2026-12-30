# RulZ Image Organizer

A Windows desktop photo organizer that works like Google Photos' People view: add folders to your
Library, and RulZ finds every photo, detects the faces in them, and groups them by person automatically.
You name people and fix any mistakes; your corrections are always kept.

Everything runs on your PC. No photos or face data ever leave your computer (the optional AI tagging sends
photos only to the AI server you choose, and asks before sending any to another computer).

**[Download](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases?q=image-organizer)** (or install it from the [RulZ AI Tools Suite](https://github.com/speedyrulz/RulZ-AI-Tools-Suite) launcher, under **Images**) · **[Wiki: guides, FAQ and troubleshooting](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Image-Organizer)**

| Dark (default) | Light |
| --- | --- |
| ![Photos timeline in dark mode](docs/screenshots/01-photos-dark.png) | ![Photos timeline in light mode](docs/screenshots/02-photos-light.png) |

![Photo viewer with the info panel](docs/screenshots/03-photo-viewer.png)

![Search filters for expression, head direction and pose](docs/screenshots/04-search-filters.png)

<sub>Screenshots show generated demo pictures, not real photos. They are from an earlier version; the current window also has
Albums, Places and Undo in the sidebar.</sub>

**Needs** 64-bit Windows 10 or 11. See [Running](#running) for how to start it or run it from source.

## Features

| Feature | In short |
| --- | --- |
| [Library](#library) | Add folders; new, changed, moved and deleted photos are picked up by themselves |
| [Backup](#backup) | Your names and albums in one file, by hand or weekly, and restore |
| [Photos and search](#photos-and-search) | A timeline by month, searched by person, expression, pose, date, age or place |
| [Dates and ages](#dates-and-ages) | Correct wrong dates; add birthdays and see how old someone was |
| [People](#people) | Automatic face groups that you name, merge, split and correct |
| [Photo viewer](#photo-viewer) | Zoom into a photo; face boxes with names; tag a face that was missed |
| [Slideshow and full screen](#slideshow-and-full-screen) | Play your photos full screen; F11 for the window |
| [Favourites, albums and On this day](#favourites-albums-and-on-this-day) | Mark and collect photos |
| [Places](#places) | Photos by country and town, offline |
| [Videos](#videos) | Play videos and find the people in them |
| [Duplicates](#duplicates) | Find identical and look-alike photos |
| [Copy, move, drag and delete](#copy-move-drag-and-delete) | Never overwrites; deletes only to the Recycle Bin |
| [Exports and sidecars](#exports-and-sidecars) | LoRA training sets, family-tree folders, XMP files |
| [Import names](#import-names) | Take over the face names that other photo programs stored |
| [AI tagging and Look for](#ai-tagging-and-search-optional) | Optional, with a vision model you choose |
| [Undo](#undo) | Ctrl+Z for people, faces, favourites, dates, birthdays, albums and imported names |
| [Dark or light](#dark-or-light) | Switch any time |

Supports JPG, PNG, WebP, BMP, GIF, TIFF and HEIC/HEIF (iPhone) photos, and the usual [video types](#videos).

### Library

Add any number of folders (subfolders included). Scans run in the background on startup, or when you click
**Scan now** (F5). New, changed, deleted and *moved or renamed* photos are picked up.

<details><summary>When photos keep their names and tags</summary>

- Files moved or renamed within the same library folder keep their face tags.
- A move to another library folder in Explorer counts as a deletion plus a new photo. A move done inside RulZ with
  [Copy to folder…](#copy-move-drag-and-delete) keeps names and tags across library folders.
- A photo whose file date changes but whose picture doesn't (a backup or copy tool, a clock change on a memory card)
  keeps its tags.
- RulZ's own thumbnails and face pictures are left out, also when its data folder is inside a library folder.
- A folder that can't be read during a scan (access denied, a network drop) keeps its photos until it can be read again.
- A photo that can't be opened while it is being analyzed (a drive or share that went away) is tried again on the next
  scan, and the scan's closing message says how many are waiting.

</details>

**Moved a whole folder?** (another drive letter, a new drive, a new name) Don't add it again. Select it on the Library
page, click **Find folder…** and pick where it is now. Your names, albums and favourites stay.

**Many files missing at once?** A scan keeps them and asks before it removes them. Smaller losses are removed as usual.

<details><summary>Find folder: what it checks</summary>

- It compares the names and sizes of the files, and the content of a sample. If a sampled file differs, it compares all.
- This step only reads. RulZ shows how many photos it found and some names of the others. The library changes when you
  click **Use this folder**.
- It refuses a folder that is already in your library (or is inside or around a library folder), one with fewer than half
  of the photos, and one where less than 95% of the compared files are the same photos.
- Before the change it saves a small backup without face pictures in the `backups` folder of the data folder. The last 3
  are kept. If that backup can't be saved, nothing changes.
- Photos that weren't found keep their names. RulZ asks before it removes them, however few they are.

</details>

<details><summary>Missing photos: when a scan asks first</summary>

In one library folder, the scan keeps the missing photos when:

- at least 50 are missing and that is more than 20% of the folder, or
- at least 10 are missing and that is more than half of the folder, or
- all of them are missing, and there are 10 or more.

RulZ then shows **Photos are missing**:

- **Find folder…** if the folder moved.
- **Remove them** removes their names, albums and favourites for good, after a second confirmation.
- **Not now** (or Esc) keeps them. RulZ asks again by itself only if more go missing. The folder shows how many are
  missing and kept, and **Decide…** asks again.

A later scan picks up kept photos whose files come back. If another picture now has the name of a kept photo, it is added
as a new photo. An edited copy of the kept photo takes its place.

The guard does not protect a few deleted or moved files, and it is not a backup.

</details>

### Backup

The **Backup** card on the Library page saves your names, birthdays, your own dates, albums, favourites, tags, face pictures
and the rest of what RulZ found out in one zip file.

> **Your photos and videos are not in it.** Keep a copy of those too.

- **Back up:** click **Choose folder…** (best on another drive), then **Back up now**.
- **Every week:** tick **Back up every week** (off by default).
- **Restore:** click **Restore from backup…** and pick a file.

<details><summary>Making backups</summary>

- The file is named like `RulZ library backup 2026-12-24 1530.zip`. RulZ reads it back and checks it before it gets that
  name. It never overwrites another file. **Cancel** in the sidebar leaves nothing behind.
- A weekly backup is due 7 days after the last one that worked. It runs only while RulZ is open, and not while the
  library has no photos. If it can't be made, the card says why.
- **Keep the last** sets how many backups stay (1 to 50, 5 by default). After a new backup, older ones of this library
  are deleted. Backups of another PC in the same folder are left alone.
- Also not in a backup: thumbnails (made again after a restore), the AI settings and API key, the undo list, and the
  settings of this PC (the look, the window, the backup settings).

</details>

<details><summary>Restoring</summary>

- RulZ shows the date of the backup and how many photos and people it has, and asks first. It checks the whole file, then
  restarts to finish. Your photos are not touched.
- **Your library as it is now is replaced.** It is kept in a folder named `before-restore-…` in the library data folder.
  RulZ never removes these folders, and they take space. Delete them yourself when you no longer need them.
- You can't restore while an AI job, a copy, an export or another job runs or waits. A running scan is stopped first.
- A backup made by a newer version of RulZ is refused. Update RulZ first.
- After the restore RulZ does not scan by itself. It shows how many photos of each folder it found. Choose
  **Find folder…** for a folder that moved (for example on a new PC), then **Scan now**. **Later** waits.
- Thumbnails are made again after the scan. **Pause** stops this, and it carries on later.
- `.xmp` sidecars that RulZ rewrote after that backup was made are left alone, as if another program had changed them.

</details>

<details><summary>If the library is damaged</summary>

When RulZ starts and finds its library file damaged, it offers **Restore from backup…** or **Close RulZ**. Pick a backup
and confirm with **Restore**. The damaged library is kept in a `before-restore-…` folder.

With no backup, move `library.db` (and `library.db-wal` and `library.db-shm`, if they are there) out of the data folder
and start RulZ again. It starts with an empty library. Keep the files you moved.

</details>

### Photos and search

**Photos** is a timeline of all photos grouped by month (by [your date](#dates-and-ages) if you gave one, else the
EXIF date taken, or the file date if there is none). Photos of which you only know the year are under
**1987, month unknown**, after that year's months.
Search by person, facial expression, head direction, body pose, date, age, place, favourite or album.

Words in one comma-separated group describe one person:

| Search | Finds |
| --- | --- |
| `Mom` | photos of Mom |
| `Mom, Dad` | photos with both |
| `smiling` | anyone smiling |
| `Mom smiling, Dad` | Mom smiling, with Dad somewhere in the photo |
| `Dad facing left` | Dad's head turned towards the left side of the photo |
| `looking down`, `side profile`, `head tilted` | anyone posed that way |
| `Mom sitting`, `standing`, `lying down`, `arms raised` | body pose |
| `2019`, `2010-2014` (also `2010 to 2014`) | photos taken in that year, or in those years (inclusive) |
| `june`, `June 2019` | photos taken in that month of any year, or of that year |
| `on this day` | photos taken on today's date in earlier years |
| `Mom 2010-2014` | Mom in photos from those years |
| `Mom age 3`, `Mom aged 3 to 5`, `Mom age 0-2` | photos where Mom was that old (needs [her birthday](#dates-and-ages)) |
| `age 3`, `smiling age 3` | anyone with a birthday, at that age |
| `favourites` | photos you marked with the heart (a comma-separated term of its own) |
| `album:Wedding`, `album:"Grandma's 90th"` | the photos in that album (use quotes when the name has more than one word) |
| `Mom, album:Wedding, favourites` | Mom, in the Wedding album, and a favourite |
| `Paris`, `France`, `Texas`, `Paris, Texas` | photos taken there (the place comes from the GPS position in the photo) |
| `Mom Paris`, `Mom smiling in Paris 2019` | Mom, smiling, in Paris, in 2019 |
| `place:Florence` | always the place, never a person or a tag of that name |

The **Filters** button shows most of these expressions, directions and poses as clickable chips; `disgusted`, `smirking`
and `not smiling` have to be typed. The chips apply to the people you
searched for, or to anyone if the search box is empty.

<details><summary>Words for expressions, directions and poses, and their limits</summary>

- **Expressions**: smiling, neutral, surprised, sad, angry, disgusted, scared, smirking (and "not smiling").
- **Directions**: facing camera, facing left/right, looking up/down, side profile, head tilted.
- **Poses**: standing, sitting, lying down, arms raised.

These are estimated automatically and won't always be right: a smirk may read as a smile, and up/down is less reliable
than left/right. The photo viewer lists each face's expression, direction and pose.

Standing and sitting are only decided when the person's ankles are in the photo, so head-and-shoulders and waist-up
shots never get those. Lying down and arms raised need only the upper body. Only people whose face was found are covered.

</details>

<details><summary>Photos without people, and leaving people out</summary>

Both are in the **Filters** panel.

- **No people** shows only photos in which no face was found. Photos still waiting to be scanned don't show.
- **Leave out person…** hides every photo of the people you pick (as many as you like), whatever else you search for:
  search `Dad` and leave out Mom for the photos of Dad without her. Click a person's chip to bring their photos back.
- A photo where the person's face was not found, or was not matched to them, still shows.

</details>

<details><summary>When a word could mean two things</summary>

The order is:

1. text in quotes
2. a person's full name
3. ages, such as `age 3` (a Look for search with exactly the same words comes first)
4. dates
5. `favourites` and `album:`
6. a person's whole word
7. places
8. AI tags and Look for searches
9. part of a name

In a group with no place you have photos from, AI tags and Look for searches come before a person's single word: with the
tag "rose", `rose` finds the tag, not Rose Smith.

- Someone named June is found by `june`, while `June 2019` means the year 2019 and keeps June as the name.
- A tag called `2019` is only reached with quotes (`“2019”`).
- Expression words keep meaning expressions: `surprise` is not the town Surprise; use `place:Surprise`.
- When a person wins over a place you have photos from, a line under the search box says so (“Florence” is taken as a
  person), and `place:Florence` finds the place.

</details>

<details><summary>How dates work</summary>

- Dates use your local time. Your own date counts first, then the date taken, then the file date.
- A photo of which you only know the year is found by the year, not by a month or `on this day`. One with only a
  month and year is found by both, but not by `on this day`.
- Years from 1800 to 2099 count. Months can be written in full or with three letters.
- Dates before 1970 are read from the photo's date taken (an approximation for time zones back then). A date before
  1901, as on a scan of an old print, counts as well.
- After the update to 2.10.0, RulZ reads the date in every photo and video once more, after a scan (*Reading
  dates…*). Only the start of each file is read.

</details>

<details><summary>Keyboard and mouse in the photo grids</summary>

| Key | What it does |
| --- | --- |
| Ctrl + mouse wheel | zoom the grid |
| Arrow keys, Home/End, Page Up/Down | move |
| Enter | open |
| Space | select (Shift + arrows extends the selection) |
| Menu key or Shift+F10 | open the menu |
| Esc | clear the selection; with nothing selected, go back from a person, an album, a place, Unsorted faces or Duplicates (Alt+Left does too) |

</details>

### Dates and ages

A scan of an old print often has the day you scanned it, and a camera clock can be wrong. Choose **Change date…** to say
when a photo or video was really taken. **Your files are not changed**: only RulZ keeps the date.

| Choice | What it does |
| --- | --- |
| **Day** | A full date, with a time of day if you know it (one photo). Several photos each keep their own time |
| **Month** | Month and year, when you don't know the day |
| **Year** | Only the year |
| **Shift** | Moves dates by days, hours and minutes, earlier or later, for a wrong camera clock |
| **Use the file's date** | Takes your date away again |

Add a **birthday** to a named person (**More ▸ Birthday…** on their page) and RulZ works out how old they were in their
photos. Search `Mom age 3`.

<details><summary>Changing dates</summary>

- **Change date…** is in the selection bar and right-click menu of the Photos page, an album, a place and a person's
  **Photos** and **Timeline** tabs. In the viewer it is the pencil beside the date, or a right-click on the photo.
- The dialog shows what the first photo's date becomes. **Ctrl+Z** undoes the change.
- A date can be from 1800 up to tomorrow.
- **Shift** leaves a photo as it is when only its month or year is known, when only its day is known and you shift by
  hours or minutes, when it has no date, or when the new date would be out of range. RulZ says how many and why.
- The viewer shows only what is known (**1987**, **June 1987**). **(corrected)** marks your date, **(file date)** one
  that is only the date of the file on disk.
- Your date stays when the file is edited, renamed or moved inside its library folder. It is lost if you remove the
  folder from the library, or move the photo to another library folder in Explorer. A copy does not get it.

</details>

<details><summary>Birthdays and ages</summary>

- Only a named person can have a birthday. The day, or the day and month, can be **Unknown**.
- The viewer shows the age beside each person, such as **Age 3**, **Age 3 or 4** or **8 months old**. The **Timeline**
  tab shows it for each year.
- A photo counts only if it has a date from you or inside the file. A file date on disk says nothing about an age.
- If photos are dated before the person was born, their page says so. **Show** lists them: the date or the name may be
  wrong.
- When you merge people with different birthdays, RulZ asks which one is right. **Cancel** changes nothing.
- Clearing a person's name also removes the birthday.
- People born on 29 February have their birthday on 1 March in other years.

</details>

### People

Faces are grouped by person automatically. Click a group, then its name, to name it. Your corrections are always kept.

- **Merge**: select several groups (hover → tick the circle) and **Merge** them, or use **Merge with…** on one person.
  Both ask first, and you can undo a merge with Ctrl+Z. Naming a group with an existing name offers to merge them.
- **Same person?** A card above the People page asks about two who look alike: **Yes, merge**, **No** or **Skip**.
- **Hide** people you don't care about. **Ungroup** dissolves a wrong group.
- **Correct** faces on a person's page:
  - **Faces** tab: select faces → **Not {name}**, **Move to…**, **Use as profile photo**, **Not a face**.
  - **Review suggestions** tab: unassigned faces that look like this person → **Yes** / **No**.
  - **Least alike first** on the **Faces** tab puts the likely wrong faces at the top.
  - **Split…** shows the look-alike groups inside one person, to move another person out.
- **Unsorted faces**: name the faces that are nobody's yet, look-alikes together, or mark them **Not a face**.
- **Birthday…** in the **More** menu of a named person: see [Dates and ages](#dates-and-ages).
- Already named faces in Lightroom, digiKam, Windows Live Photo Gallery or Picasa? See
  [Import names](#import-names).

<details><summary>Same person?, Split and Unsorted faces</summary>

- **Same person?** Yes merges at once (RulZ asks which name stays if both have one). **No** is remembered, also after
  **Apply and regroup**. **Skip** and the close button last until RulZ restarts. Hidden people are not asked about, nor two
  who appear together in two or more photos or at the same time in a video.
- **Least alike first** shows a percentage on each face and lists photos and videos apart. It is only a hint.
- **Split…** is on the **Faces** tab and in the **More** menu. **Coarser** and **Finer** change the groups. **Move to a
  new person…** or **Move to…** takes a group out; the rest, and the **Not sure** faces, stay.
- **Unsorted faces** is a button on the People page. Faces in videos and small faces are off until you switch them on.
  **Select batch**, then **Name or move…** or **Not a face**. Its **Not faces** view has **This is a face** to take that
  back; an earlier name does not return.
- **Ctrl+Z** undoes answers, moves and marks.

</details>

<details><summary>More on a person's page</summary>

- **Select photos** on the **Photos** or **Timeline** tab, as on the Photos page: copy to a folder, favourite, add to an
  album, or **Delete…** (to the Recycle Bin). Right-click for the rest.
- **Often with** (once the person has a name): the people who share the most photos with them, with how many. Click one
  to search the photos with both.
- The **Timeline** tab shows their photos by year, and opening one from there marks their face in the viewer.

</details>

<details><summary>Face grouping sensitivity</summary>

On the Library page, move it towards *Stricter* if different people get mixed, or towards *Looser* if one person is split
into many groups, then press **Apply and regroup**. Named people and manual corrections are never undone.

</details>

### How corrections stick
- Faces you assign by hand are never moved automatically.
- Once you say a face is *not* someone, it will never be auto-assigned to them again, even if you say so
  while a scan is grouping faces.
- Faces from a dissolved group can still join existing people, but won't re-form the same group.
- Two people you said are different are not grouped together again, unless you later merge them yourself.
- A face you tag by hand stays, even on a photo the scan hasn't analyzed yet.
- When a photo file changes (an edit, or a rating or tags another program writes into it), it is analyzed
  again and your corrections move over to the same faces found again in the same places. Boxes you drew
  stay unless the picture was rotated, mirrored or cropped.

### Photo viewer

Face boxes with names: click any face to say who it is, confirm it, remove it from a person, or mark it "not a face".
**Tag a face** (person+ icon) lets you drag a box around a face that wasn't detected.

**Zoom** into a photo with the mouse wheel or `+` and `-`, drag to move around, and press `0` to fit it again. Zoom is
for photos only, not videos.

| Key or mouse | What it does |
| --- | --- |
| ← / →, Page Up / Page Down (Space: forward) | previous or next photo |
| Mouse wheel | zoom at the pointer |
| `+` (or `=`) and `-` | zoom in and out |
| `0` | fit the photo |
| Double click (not on a face) | zoom in there; again to fit |
| Drag, when zoomed in | move around the photo (the middle button too) |
| F11 | full screen and back |
| `F` | face boxes on or off |
| `I` | info panel on or off |
| `H` | favourite |
| Esc | close |

[Videos](#videos) have a few more keys.

<details><summary>More about zoom</summary>

- The bar shows the zoom in percent while you are zoomed in. 100% is one photo pixel per screen pixel.
- It goes up to 400%, and for a small photo to at least 4 times the fitted size. It never gets smaller than fitted.
- A double click goes to 100%. When 100% is less than 1.25 times the fitted size, it goes to 2.5 times the fitted size.
- Zoomed in, a large photo is read again in more detail (up to 50 megapixels).
- The next photo starts fitted. Resizing the window keeps the zoom.
- While zoomed in, a drag moves around the photo. Fit it first to drag it out to another app.
- While tagging a face, the left button draws the box: move around with the middle button.

</details>

### Slideshow and full screen

Click **Slideshow** to show photos full screen, one after the other. It is on the **Photos** page, a person's page, an
album, a place and the **On this day** card.

- It plays what the page shows, search and filters included. With 2 or more photos selected, only those.
- **Videos are skipped** unless you switch **Videos** on.
- Move the mouse or press a key to see the bar: previous, pause, next, seconds per photo, **Shuffle**, **Videos**, close.

| Key or mouse | What it does |
| --- | --- |
| Space, or a click on the picture | pause and play |
| ← / →, Page Up / Page Down | previous or next |
| `H` | favourite |
| `M` | mute or unmute videos |
| Esc or F11 | close |

**F11** shows the RulZ window itself full screen, in the viewer too, and F11 again puts it back. On the main pages Esc
also leaves full screen.

<details><summary>More about the slideshow</summary>

- A photo stays 5 seconds; choose 2, 3, 5, 8, 12 or 20. The seconds, **Shuffle** and **Videos** are remembered.
- At the end it starts over. **Shuffle** shows each one once in a random order, then makes a new order.
- With **Videos** on, a video plays to its end with sound, using the viewer's volume and mute.
- The bar and the pointer hide after a moment. They stay while the slideshow is paused.
- While it plays, Windows keeps the screen on. Pausing or minimizing lets it sleep again. Minimizing also pauses;
  clicking on another monitor does not.
- Photos that are gone or can't be opened are skipped.
- A copy or move of files pauses a video and lets go of its file. Messages RulZ shows by itself wait until you close the
  slideshow.

</details>

### Favourites, albums and On this day

- **Favourites**: the heart button in the viewer (or `H`), **Favourite** in the selection bar, or **Add to favourites**
  in a photo's right-click menu. Search them with `favourites`.
- **Albums** (sidebar, between People and Places; Ctrl+3): your own collections. Make one with **New album**, then add photos with **Add to
  album…**. Search one with `album:Name`. Deleting an album never deletes photos.
- **On this day**: while the search box is empty, the Photos page can show a card of photos taken on today's date in
  earlier years.

<details><summary>More about favourites, albums and On this day</summary>

**Favourites**

- Favourite photos wear a small heart in the grids.
- A favourite stays with the photo when the file is edited, renamed or moved inside the library, or moved with Copy to
  folder. It does not survive a move in Explorer between library folders (RulZ sees a deletion plus a new photo), the
  same as names and tags.

**Albums**

- **Add to album…** is in the selection bar, a photo's right-click menu and the viewer.
- Open an album to see its photos by month. **Remove from album**, **Use as cover**, rename and delete are there.
- Photos of a deleted album stay on your PC and in your library.
- An album's name is unique, ignoring capitals and extra spaces.

**On this day**

- The card shows a few thumbnails per year, latest year first. Click a photo to open them in the viewer, **See all** to
  search `on this day`, or the close button to hide it until tomorrow.
- It only shows when there are such photos, and 29 February appears on 28 February in years without one.

</details>

### Places

Your photos by where they were taken (sidebar, between Albums and Library; Ctrl+4, and Ctrl+5 is Library). RulZ reads the GPS position a phone or
camera saved in the photo and files it under the nearest sizeable town. It works offline; nothing is sent anywhere.

<details><summary>How places are chosen</summary>

- The nearest town counts, with a small lean towards bigger towns.
- A photo more than 50 km from any town goes under **Away from towns** in its country, and one more than 250 km from any
  town under **Far from any town**.
- Limits: the country can be wrong close to a border. Towns under 15,000 people (capitals excepted) are filed under a
  bigger one. Names are the main names in GeoNames ("Munich", not "München").

</details>

<details><summary>The Places page</summary>

- It lists countries (A to Z) with a tile for each town: its newest photo, the town and the photo count. A state is
  added when a country has two towns of one name, such as the two Springfields.
- Click a tile to see that place's photos by month. The selection bar and the right-click menu have Favourite, Add to
  album… and Copy to folder…. Clicking **Places** in the sidebar again goes back to the overview.
- The page says how many photos have no location, and how many are not read yet (a scan reads them). A phone stores the
  location only when that is on for the camera, and messaging apps usually remove it.
- The viewer's details name the place ("Paris, Île-de-France, France") as a link that opens it.

</details>

<details><summary>Searching by place</summary>

- Search by town, state or country: whole names, capitals and accents ignored. `usa`, `uk`, `holland` and a few more
  usual names work, and `new york` also finds New York City.
- Only places you have photos from count.
- A town of 100,000 people or more also finds photos taken just outside it (the Las Vegas Strip is filed under Paradise,
  Heathrow under Feltham), while the tiles stay exact.

</details>

<details><summary>The place list</summary>

The place list is a small file in `assets` (`places.tsv.gz`). If it is missing or damaged, the page says so and the rest
of RulZ works as before.

Place names: GeoNames (geonames.org), CC BY 4.0,
reduced to capitals and towns with 15,000 people or more.

</details>

### Copy, move, drag and delete

- **Copy to folder…**: copies the selected photos to a folder on your PC. Untick **Keep the originals where they are** to
  move them instead. RulZ never overwrites anything.
- **Move to Recycle Bin…**: asks first, then removes the selected photos the careful way described under
  [Duplicates](#duplicates). Undo in RulZ doesn't cover it.
- **Drag photos into other apps**: drag a photo to Explorer, a chat or an editor. Other apps only get a copy. In
  the viewer this works while the photo is fitted, not zoomed in.

> **Warning:** a move to a folder outside your library takes the photo out of RulZ.

<details><summary>Copy to folder: names, moves and what is skipped</summary>

- It is in the selection bar and in a photo's right-click menu. Pick the folder with **Browse…** (it can make a new one).
  The last folder and the tick box are remembered.
- **Taken names**: the new file becomes `photo (2).jpg`, `photo (3).jpg` and so on. It also gets a different name if a
  sidecar with its name (`photo.xmp`) is already there, or if another photo copied with it has the same name with
  another ending, so it never ends up with another picture's sidecar.
- **Copies**: a copy never changes the original. If it lands in a library folder, the next scan adds it as a new photo.
- **Moves inside the library**: a move into a library folder (or one of its subfolders) keeps the photo's names, faces and
  AI tags, unlike a move in Explorer, which RulZ sees as a deletion plus a new photo.
- **Moves to another drive**: it copies first and removes the original only once the copy reads back identical.
- **Skipped, and listed when it finishes**: a missing file, a move into the folder a photo is already in, and a move into
  a library folder of a photo that changed since the last scan.
- **Sidecars**: `.xmp` files are never copied, moved or removed with the photos, so a moved photo's sidecar stays behind
  in the old folder.

</details>

<details><summary>Move to Recycle Bin: where it is and what is skipped</summary>

- Select photos on the Photos page or on a person's page, then use the bin button or **Delete…** in the bar, or
  right-click.
- What can't go to the Recycle Bin (a network drive, a USB stick, a file that changed since the last scan) is skipped and
  listed.
- The photos' names, favourites and albums go with them. Restore the files from the Recycle Bin and the next scan adds
  them again as new photos.

</details>

<details><summary>Dragging photos out</summary>

Drag from the Photos page, a person's page, an album, a place or the viewer. With several selected, dragging one of them
takes them all. The photo itself stays where it is.

</details>

### Exports and sidecars

- **Export training set…**: one picture of each of a person's faces, as JPEG files for LoRA training.
- **Export for family tree…**: copies of a named person's photos and videos, with a portrait and a list for Excel.
- **Write XMP sidecars**: names, face positions and favourites in small `.xmp` files next to your photos, for Lightroom,
  digiKam and others. They are written only when you ask.

The exports are in the right-click menu of a person on the People page, and under **Export** on their page. They run in the
background with **Cancel** in the sidebar and end with a summary. Your photos are never changed.

Both exports leave out, and list, a photo whose file is missing, has changed since the last scan (scan first), or couldn't
be read at the last scan: the faces RulZ knows may not belong to the file on disk.

<details><summary>Export training set: options and rules</summary>

| Option | What it does |
| --- | --- |
| Folder | By default a new folder named after the person, beside the last one you exported to |
| **Crop** | *Face and shoulders* (a square around the face, about 2.2 times its size and a little lower, kept inside the photo) or *Whole photo* (once per photo, for their biggest face that is big enough) |
| **Size** | The longest side: 1024 by default, 768, 1536 or the original. A picture is never enlarged |
| **Only photos where they are the only person** | Narrows it |
| **Only faces you confirmed or tagged** | Narrows it |
| **Write a .txt with each image** | A text file (same name) with your trigger word, if you typed one, then the photo's AI tags (empty if there is neither) |

- Captioning itself stays in the Training Captioner.
- Faces you marked "not a face" are never used, and faces under 128 pixels on the photo are skipped.
- The dialog says "About N images" (counted the way the export will).
- Files are named `Anna_0001.jpg`, quality 95, oriented, sRGB (transparent pictures on white) and without metadata.
  Numbering carries on after files already in the folder and nothing is overwritten.
- The summary says what was written, where (only when something was), and what was skipped and why.

**The folder can't be inside a library folder**, because the copies would be scanned in as new photos:

- Export refuses such a folder when you press it, and the default is never inside one (otherwise
  `Documents\RulZ exports`).
- **Add folder…** on the Library page refuses a folder an export is writing to.
- An export stops if its folder becomes part of the library while it runs.

</details>

<details><summary>Export for family tree: what is in the folder</summary>

- The photos and videos (the originals stay), named `Anna_2019-06-02_IMG_1.jpg`. It is [your date](#dates-and-ages)
  if you gave one, with only what you know (`Anna_1987_IMG_1.jpg`, `Anna_1987-06_IMG_1.jpg`). Else it is the date
  taken from the photo's EXIF when it is copied, or `undated` when it has none.
- `portrait.jpg`: their profile photo, face and shoulders, up to 1024 pixels. It needs a photo of them; there is none for
  someone who is only in videos.
- `photos.csv` (opens in Excel): file, date taken, original path, the other named people in the photo, albums.

The list of photos, names and albums is read once at the start, so edits made while it copies don't mix in. Nothing is
overwritten; a taken name becomes `... (2)`. The folder can be added to any family-tree program. A cancelled export makes
no portrait; the CSV lists what was copied.

</details>

<details><summary>XMP sidecars: what is written, and when</summary>

`photo.jpg` gets `photo.xmp`, with the names of the people in it, where their faces are, and a 5-star rating for
favourites. Photos themselves are never changed.

**Where to find it**

- The whole library: **Write XMP sidecars…** in Library ▸ Other photo programs.
- The selected photos: **Write XMP sidecars** in the Photos selection bar or a photo's right-click menu.
- One person's photos: the person's **Export** menu.

**The rule: RulZ replaces only a sidecar it wrote itself, and never deletes one**

- It remembers a fingerprint (SHA-256) of exactly what it wrote. A sidecar is replaced only while it still matches,
  checked again right before the file is replaced.
- A sidecar from another program, or one RulZ wrote that another program has changed since (Lightroom, digiKam,
  exiftool...), is left alone and counted.
- A new sidecar is only made where there is none, and never over one another program makes at the same moment. Links are
  never followed.
- A photo that no longer has a named person or a rating gets its own sidecar rewritten without them. Nothing is removed,
  and no new sidecar is made for it.

**Left out, and listed**

- a missing photo, one changed since the last scan or that couldn't be read then, and a photo that is a link
- a photo with the same name as another picture or a video in its folder: `a.jpg` and `a.png`, a raw file such as
  `a.cr2`, or a Live Photo's `a.mov`, would share `a.xmp`

**Copy to folder** leaves a moved photo's sidecar behind in the old folder, and gives the photo a different name if a
sidecar with its name is already in the new one.

</details>

### Import names

Did you already name faces in another photo program? Choose **Import names…** in **Library ▸ Other photo programs**.
RulZ reads the names, matches them to the faces it has found itself, and shows you a list. Nothing changes until you
press **Import**, and **Ctrl+Z** undoes the whole import.

**RulZ only reads.** Your photos, `.xmp` files and `.picasa.ini` files are never changed.

| Where RulZ looks | Written by, for example |
| --- | --- |
| `.xmp` files beside your photos (`photo.xmp` or `photo.jpg.xmp`) | Lightroom, digiKam |
| Inside JPEG files | Lightroom, digiKam, Windows Live Photo Gallery, Picasa |
| `.picasa.ini` or `Picasa.ini` in a photo's folder | Picasa |

Some programs only write names to the files when you tell them to.

<details><summary>The list, and what you can choose</summary>

- Each name has a tick, a few face pictures, **Existing person** or **New person**, and how many faces it gets.
  Untick the names you don't want.
- A name goes to the person who already has it (capital letters don't matter). Else a new person is made.
- **Also move faces that RulZ put with someone else** is off at first. Tick it to also move faces that RulZ sorted by
  itself to another name than the one in the file.
- If two of your people have the same name, that name can't be imported. Rename or merge them first.
- A line says what was left out. **Show details** lists files and folders, each with the reason.
- The reading runs in the background, and **Cancel** stops it. It waits while RulZ does something else, such as a scan.
  If some photos haven't been scanned yet, RulZ asks to scan them first.
- If you are in the viewer or another window when it ends, the list opens after you close it.

</details>

<details><summary>What is left alone or left out</summary>

- **Your own choices are never changed**: a face you named, "not a face", "not this person" and "not the same
  person".
- Only faces that RulZ found can get a name. A name whose face RulZ didn't find is counted, and no face box is made.
- Only the faces that match get the name. The other faces of an unnamed group stay in their group.
- A name needs a box around a face. Keywords and tags without a box are not used.
- When it isn't clear which face a name means, or two files give one face different names, nothing is imported for it.
  For some turned photos this can be every name in the photo.
- Videos are left out. Names inside other picture types, such as HEIC, PNG or TIFF, are not read (their `.xmp` and
  `.picasa.ini` files are).
- Also left out: photos that are missing or changed since the last scan, folders that can't be reached, links, damaged
  or far too large files, and a `photo.xmp` that could belong to two files (`photo.jpg` and `photo.png`, say).
- Sidecars that RulZ wrote itself and nobody changed since are not read.

</details>

### Dark or light

Dark is the default, and the first launch asks which look you want (*Choose your look*). Switch any time with the **Light
mode / Dark mode** button at the bottom of the sidebar, in **Library ▸ Appearance**, or with Ctrl+Shift+L. The change
applies immediately and is remembered.

![Choose your look](docs/screenshots/05-choose-your-look.png)

### Undo

**Ctrl+Z** undoes your last change to people, faces, favourites, dates, birthdays or albums. An import of names is
one change. The **Undo** button at the bottom of the
sidebar shows the last change; its arrow lists up to the last 50. There is no redo.

**Not undone:** scans, **Apply and regroup**, adding or removing library folders, AI tagging and Look for, **Copy to
folder**, **Move to Recycle Bin**, **Duplicates**, exports, XMP sidecars, **Remove them** for missing photos, **Find
folder…** and restoring a backup.

**Every update of RulZ clears the undo list.**

<details><summary>What Undo covers, and when it can't</summary>

- **Covered**: a name, a merge, an ungroup, a split, a **Same person?** answer, hiding someone, a profile photo, a face
  you moved, confirmed, said no to, tagged or removed, "not a face" (and taking it back), a favourite, a date, a
  birthday, albums made, renamed, deleted, filled or emptied, or given a cover, and an import of names (all at once,
  with the people it made).
- A text box you are typing in keeps Ctrl+Z for its own text.
- Picking a change in the button's list undoes it and everything after it, newest first. After each change a short
  message at the bottom of the window offers **Undo** too.
- The last 50 changes are kept with your library, so they can still be undone after RulZ restarts.
- **Apply and regroup**, removing a folder, removing duplicates, moving photos to the Recycle Bin and updating RulZ clear
  the list, since older changes can no longer be undone safely after them. Undo waits while they run.
- **Find folder…** keeps the list: earlier changes can still be undone after it. A restore leaves the list empty.
- RulZ checks first that nothing changed since: if a scan re-analyzed those photos, a face was grouped into a person you
  made, or a photo was removed, it says so and undoes nothing. That change and the ones before it are then taken off the
  list. Nothing is ever partly undone.

</details>

<details><summary>Opening a library from before 1.10.0</summary>

The first time 1.10.0 or newer opens a library made by an older version, it updates the library once for undo and keeps a
copy of it as it was, `library-before-1.10.0.db`, next to `library.db`. That copy is never overwritten; if the update
didn't finish the first time, the next try also keeps a fresh copy, `library-before-1.10.0-2.db`.

</details>

A library can be open in one RulZ at a time: starting a second one says "RulZ Image Organizer is already open."

### Duplicates

Open it with **Find duplicates…** on the Library page. It has two lists:

- **Identical files**: files with the same content. All but one of each group are ticked.
- **Look alike**: a smaller, recompressed or slightly brighter copy, or two shots in a row where little moved. Nothing is
  ticked: look at them first.

Ticked photos go to the Recycle Bin when you press **Move to Recycle Bin…** and confirm. One photo of each group always
stays, the one marked **Keep**.

> **Nothing is deleted for good.** RulZ only uses the Recycle Bin, and checks for each photo that it really arrived there.
> Undo in RulZ doesn't cover this; restore files from the Recycle Bin, and the next scan adds them again as new photos.

**What moves to the photo that stays:**

| | Identical files | Look alike |
| --- | --- | --- |
| Favourite, albums (and being an album's cover) | yes | yes |
| A [date you gave](#dates-and-ages), if the one that stays has none of yours | yes | yes |
| Names you gave to faces, boxes you drew, "not a face", "not this person", "not the same person", profile photos | yes | no |
| AI tags and Look for answers, if the one that stays has none | yes | no |

<details><summary>How photos are compared, and which one is kept</summary>

- Identical files are found by their size and a fingerprint, and RulZ compares the files completely before it moves one.
- Photos with almost no detail (a plain sky, a blank page) are left out of **Look alike**, and so are turned or cropped
  copies. Of identical files only one is shown there, the one the other list suggests to keep.
- RulZ suggests keeping the photo with the most pixels, then the one with the most of your work on it (names, a
  favourite, a date you gave, albums).
- Right-click another one for **Keep this one instead**, or for **Not duplicates**, after which those photos are never
  shown together again. A double click opens the group in the viewer.

</details>

<details><summary>Different choices about the same face</summary>

If you made different choices about the same face in two identical files (two names, or a name on one and "not a face" or
"not this person" on the other), the photo is skipped and listed, so neither choice is lost.

With look-alikes, a name that is only on a removed photo goes with it. If they turn out to be identical files, they are
treated as such.

If both photos have a date from you and the two differ, the one that stays keeps its own, and the result says how many
had another date.

</details>

<details><summary>How a photo is kept safe on its way to the Recycle Bin</summary>

- Until a photo has arrived, RulZ keeps a second name for the file (`.rulz-guard-…`, next to it), so a crash or a power cut
  can't lose it: the next scan puts it right.
- If a photo left its folder and isn't proven to be in the Recycle Bin, it gets its name back and the whole job stops. If
  another file has that name by then, the photo becomes `name (2)` and keeps its names and albums.
- Identical files are compared byte by byte right before one goes.
- If another program puts a different file under the photo's name in that moment, RulZ keeps the photo (as `name (2)` if
  need be). Should Windows have taken the other file instead, the report says so, and you can restore it from the Recycle
  Bin.

</details>

<details><summary>What is skipped, and listed when it finishes</summary>

- Photos on a network drive, a USB stick or a memory card, which have no Recycle Bin that RulZ can rely on, and photos on
  a drive formatted as exFAT or FAT32, where RulZ can't keep its second name for the file. They are shown, but can't be
  ticked. (A USB hard disk formatted as NTFS that Windows treats as a fixed drive works.)
- A photo that doesn't fit in the drive's Recycle Bin (Windows would delete older files in it to make room; RulZ leaves 5%
  of it free), or whose drive or PC is set to delete files at once.
- Read-only files, links, files that have a second name (hard links), files that are only in the cloud, and paths of 260
  characters or more.
- A photo that is open in another program, is missing, or has changed since the last scan, or whose group's kept photo is.
- Photos you marked as **Not duplicates** in the meantime.

`.xmp` sidecars are never moved or removed, so a removed photo's sidecar stays in its folder.

</details>

<details><summary>Photos added before 1.13.0</summary>

To compare photos, and to read dates before 1901 and the place a photo was taken, RulZ reads every photo added before
1.13.0 once more in the background, after a scan ("Reading photo details…"). Until that is done, the Look alike list says
how many are left.

</details>

## Videos

Videos in your library folders (`.mp4`, `.mov`, `.mkv`, `.avi`, `.webm`, `.mts` and the other usual types) are listed with
the photos, and RulZ finds the people in them. Open one like a photo; it **never starts by itself**.

Finding the people takes a while the first time. It runs in the background after your photos, and **Library ▸ Videos ▸
Find people in videos** turns it off.

> **Warning:** opening the library in 1.14.0 or older takes the videos out of it, with the names you gave people in them
> and their places in albums and favourites. See *Going back to 1.14.0* below.

<details><summary>In the timeline and in search</summary>

- Each video has a picture, its date, and its length shown on a small play badge. The date is the one the file itself
  records, or the file date if it records none.
- The word `videos` finds only videos: `videos`, `Mom videos 2019`, `videos of Mom`, `Mom in videos`, `videos from 2019`.
  A photo search without that word finds photos and videos together.

</details>

<details><summary>Playing</summary>

- A video shows its picture first. Under it are play and pause, a position bar (click anywhere on it to go there; the
  stretches where the person you opened it for is on screen are marked), the time, mute and volume.
- At the end it stops on the last picture, and play starts it over.
- The sound plays on your default device. A video without sound, or a PC with no sound device, plays silently.
- Playing a video only uses the processor, never the graphics card.
- A video that can't be played shows why and an **Open with default app** button.
- A [slideshow](#slideshow-and-full-screen) skips videos unless you switch **Videos** on. The viewer's zoom is for photos
  only.

</details>

<details><summary>Keys in the viewer, for a video</summary>

| Key | What it does |
| --- | --- |
| Space | play or pause (a photo: next photo) |
| Left, Right, Page Up, Page Down | previous or next item, also after you clicked the position bar |
| `,` and `.` | 5 seconds back and forward |
| M | mute and unmute |
| F11 | full screen and back |
| Esc | close the viewer (the video stops and its file is let go of) |
| Enter on a person's row | go to where they appear |
| Menu key or Shift+F10 on a row | correct who it is |

</details>

<details><summary>People in videos</summary>

- The info panel lists each time someone comes on screen, with the time they are on screen ("0:12 – 0:48"). Click a row to
  go to that moment, paused, with their face marked.
- The **more** button, a right-click, or the Menu key corrects who it is, as on a photo.
- On a person's page, a face from a video has a play badge and opens the video at that moment.
- The face boxes show only while the video is paused on the picture they were found in.
- **Tag a face** (drawing a box) and the AI buttons are for photos and are switched off for a video.

</details>

<details><summary>How long finding people takes, and switching it off</summary>

- As a guide, on a desktop PC a 1080p video took about a tenth of its length (a 10-minute clip about 1 minute), and a 4K
  HEVC video as phones record it about half its length (a 10-minute clip about 5 minutes); more with many faces or on a
  slower PC. Listing a video and making its picture takes a second or two.
- **Pause** keeps its place: the scan carries on in the same video later.
- With **Find people in videos** off, videos are still listed, shown and played; nobody is looked for in them. Switching it
  on starts a scan for the videos that wait.

</details>

<details><summary>What leaves videos out</summary>

- The short clip an iPhone keeps beside each Live Photo (same name, `.mov`, a few seconds) is skipped, so you don't see
  every picture twice.
- **Send to Image Preparer**, **Write XMP sidecars**, the AI tagging and **Export training set** take photos only; with
  videos selected they leave them out and say how many.
- **Copy to folder…** copies and moves videos like photos.

</details>

<details><summary>Going back to 1.14.0</summary>

The older version doesn't know videos. Opening the library there takes the videos out of it, with the names you gave people
in them and their places in albums and favourites. Your video files and everything about your photos stay as they are.
Scanning again in 2.0.0 or newer lists the videos again.

</details>

## Send to the Image Preparer

With the RulZ AI Tools Suite launcher installed, **Send to Image Preparer** opens the selected photos in RulZ Image
Preparer. The launcher asks you first; nothing is moved or copied.

<details><summary>Where the button is, and what is left out</summary>

- It is in the selection bar on **Photos**, beside **Copy to folder...**. The photos can be in different folders.
- After **Export training set** finishes and something was written, its result box also has the button. It sends the folder
  the set was saved in.
- Photos whose file is gone, and files the launcher would refuse (a network path, a type Send to does not list), are left
  out, and the message says how many.
- The button only shows while the launcher's `%APPDATA%\RulZ AI Tools Suite\send` folder exists (`RULZ_SEND_DIR` names
  another one, or blank for none).

</details>

## AI tagging and search (optional)

A vision AI model can describe your photos in more detail than the face models, and check them for things you name. It is
off until you turn it on in **Library ▸ AI tagging and search**, and RulZ never sends a photo anywhere while it is off.

**1. Choose the server** (Library ▸ AI tagging and search):

| Option | What it uses |
| --- | --- |
| **Off** | Nothing (the default) |
| **My own server** | Any OpenAI-compatible server: Ollama, LM Studio, vLLM or a running llama-server |
| **Training Captioner's server** | The server you already set up in the Rulz Training Captioner |

**2. Test connection** sends a small red test picture and checks that the model names its colour, so you know it can see
images.

**3. Use it** from the **AI** button on the Photos page, the selection bar, a photo's right-click menu or the viewer:

- **Tag photos with AI**: the model lists what it sees in each photo.
- **Look for something**: type what to look for, for example `red sweater`, and the model answers YES or NO for each photo.

> **Warning:** if the server is on another computer, your photos are sent there. The card says so in red, and RulZ asks
> before it sends the first photo to each such server, every time it starts (so an address that changes, in the Training
> Captioner too, is asked again).

<details><summary>Setting up your own server</summary>

- Addresses: Ollama `http://127.0.0.1:11434/v1`, LM Studio `http://127.0.0.1:1234/v1`.
- Type the model name or press **Load models**. It must be a vision model. For Ollama that is for example `qwen2.5vl:7b` or
  `gemma3`, installed with `ollama pull qwen2.5vl:7b`.
- Several addresses separated by commas share the work.
- If a server doesn't accept the connection within 10 seconds (asleep, firewalled, gone), RulZ counts it as down: with
  several addresses the others take over its photos, and when none answers the job stops. A server that refuses 5 photos in
  a row and a plain test picture too (wrong model name or key, a model that doesn't fit in memory) also counts as down.

</details>

<details><summary>Using the Training Captioner's server</summary>

- For power users who already set up the Rulz Training Captioner. RulZ reads its server settings
  (`%APPDATA%\RulzCaptioner\settings.json`, or `RULZ_CAPTIONER_DIR`) and never changes them.
- With an external server (Ollama, LM Studio…) it uses the same address and model.
- With the Captioner's llama.cpp setup it uses the Captioner's llama-server while that runs (one that is still loading its
  model is waited for). Otherwise it starts its own copy on its own ports (from 8190), which closes with RulZ, with **Stop
  AI server**, or when you switch AI off or to another server.
- Two copies of the model need the VRAM twice.

</details>

<details><summary>Tagging and Look for in detail</summary>

- **Tags** are things such as people and their clothing, objects, places, weather, colours and the kind of picture. They
  show in the viewer's info panel (click one to search for it).
- **Look for** takes several things separated by commas, over this photo, the selected photos, the photos shown, or all
  photos. When you start it from the Photos page the matches show up there as they are found. Searching for the same text
  later shows the results straight away.
- Only one AI job runs at a time; its progress shows in the sidebar with **Stop** (requests already sent finish first, and
  everything found so far is kept). It can run while a library scan runs.
- Model output and llama-server messages go to `ai.log` in the library data folder.

</details>

<details><summary>What is kept, and what is asked again</summary>

- Tags and YES/NO answers are stored in the library, so nothing is asked twice. Photos that were already tagged or checked
  are skipped unless you tick **Tag again** / **Check again**.
- An edited photo (a changed file) counts as not tagged or checked yet. A deleted photo takes its results with it.
- **Forget the selected search** (in the Look for dialog) or **Clear AI results…** (Library) remove them.
- Answers that can't be read (neither YES nor NO, a hedge like "not sure" or "yes, maybe", or a reply cut off at the token
  limit) and failed requests are not kept, so the next run asks again.
- When everything was checked before, the dialog's button reads **Show results** and nothing is sent (and no llama-server
  is started).

</details>

<details><summary>Searching AI results</summary>

- The search box finds AI results together with people and expressions: `Mom, red sweater` finds photos with Mom where the
  AI found a red sweater.
- Photos are found by any of a tag's words: `sweater` finds `red sweater`, and a trailing s doesn't matter (`dogs` finds
  `dog`).
- Someone's full name, and groups made only of expressions, directions or poses (`smiling`), still mean what they did.
- Other words are looked up in the Look for searches and AI tags, as written (`woman in red dress`), before
  one word or part of a name:
  `car` finds the tag "car", not Carl (`carl` still finds Carl).
- Text in quotes, like `“smiling”`, means only the AI's results for exactly that text. RulZ uses quotes itself when it
  shows Look for results or when you click a tag.
- For a Look for search, a NO answer beats a tag with the same words. A saved search is used whole even when it contains
  "and" (`salt and pepper`).
- A Look for over all photos or the photos shown fills the search box. One over one photo or a selection leaves it alone,
  and **Show results** in the sidebar shows the matches.

</details>

<details><summary>Advanced… (prompts, limits and image size)</summary>

**Advanced…** holds the instructions (system prompts) and questions RulZ sends, the token limits, the temperature, the
image size sent (1024 px), requests at a time, the reply timeout, thinking on/off and the port for RulZ's own llama-server.

- The page is locked until you tick *I understand*, and saving asks again, because RulZ reads the replies by their format:
  tagging must reply with a comma-separated list and Look for with a reply that starts with YES or NO.
- `{query}` in the Look for question is replaced by what you look for.
- **Restore defaults** puts the built-in prompts back. Prompts you never edited follow improvements in later versions.
- Results saved before a change stay as they are.

</details>

## Running

Needs 64-bit Windows 10 or 11. Running from source needs Python 3.10 or newer.

**Packaged app:** run `dist\RulZ Image Organizer\RulZ Image Organizer.exe` (the whole folder must stay together; you can
copy it anywhere and pin the .exe to Start/taskbar).

**From source:**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
```

**Build the .exe:** `powershell -ExecutionPolicy Bypass -File .\build.ps1` (add `-Test` to run the tests first; GitHub
Actions always does).

### Where your data is

Library data lives in `%LOCALAPPDATA%\RulZ Image Organizer`:

| What | Where |
| --- | --- |
| Database, thumbnails, face crops, AI results | in that folder |
| Preferences (theme, window size) | `settings.ini` |
| AI settings | `ai_settings.json` (a broken file is set aside as `ai_settings.bad-<time>.json`) |
| AI messages | `ai.log` |
| Small backups made by **Find folder…** | `backups` |
| Your library from before a restore (never removed by RulZ, takes space) | `before-restore-…` folders |

Set `RULZ_DATA_DIR` to use a different location, and `RULZ_THEME=light|dark` to force a theme for that run.

## How it works

<details><summary>Which part is in which file</summary>

| Part | File |
| --- | --- |
| Face detection: OpenCV **YuNet** (`models/face_detection_yunet_2023mar.onnx`) | `rulz/faces.py` |
| Face recognition: OpenCV **SFace** 128-d embeddings (`models/face_recognition_sface_2021dec.onnx`) | `rulz/faces.py` |
| Expressions: **FER+** emotion model (`models/emotion-ferplus-8.onnx`) on the aligned face crop | `rulz/faces.py` |
| Dates and ages | `rulz/dates.py`, `rulz/ui/date_dialog.py`, `rulz/ui/birthday.py` |
| Head direction: yaw/pitch/roll from the 5 face landmarks; search vocabulary | `rulz/attributes.py`, `rulz/search.py` |
| Body pose: MediaPipe **BlazePose** person detector + 33 body landmarks, run around each face; joint-angle rules | `rulz/body.py` |
| Grouping: match to existing people (centroid + nearest face), then link remaining faces into new groups | `rulz/clustering.py` |
| Merge suggestions, least alike, split and unsorted batches | `rulz/clustering.py` |
| "Same person?" card, Split view, Unsorted faces page | `rulz/ui/merge_card.py`, `rulz/ui/split_view.py`, `rulz/ui/unsorted_page.py` |
| Scanning, thumbnails, moved-file detection, the guard for many missing files | `rulz/scanner.py`, `rulz/imaging.py` |
| Find folder… (a library folder that moved) | `rulz/relocate.py` |
| Backup and restore | `rulz/backup.py` |
| Making thumbnails and face pictures again after a restore | `rulz/rebuild.py` |
| Reading videos, and the player | `rulz/video.py`, `rulz/ui/player.py` |
| Places: GPS position to country and town | `rulz/places.py` |
| Undo | `rulz/undo.py` |
| Copy to folder, and moves | `rulz/transfer.py` |
| Training-set and family-tree exports, XMP sidecars | `rulz/export.py`, `rulz/xmp.py` |
| Import names from other photo programs | `rulz/import_names.py`, `rulz/ui/import_names.py` |
| Send to the Image Preparer | `rulz/rulz_sendto.py` |
| AI tagging and Look for: settings and prompts, OpenAI-compatible requests, background jobs, llama-server for the Training Captioner's llama.cpp setup | `rulz/ai/` |
| Finding duplicates (content, perceptual hashes) and moving your work to the photo that stays | `rulz/duplicates.py` |
| The Recycle Bin (Windows' own file operation, checked for each file) | `rulz/recycle.py`, `rulz/remove.py` |
| SQLite storage (WAL) | `rulz/db.py` |
| The slideshow | `rulz/ui/slideshow.py` |
| Qt (PySide6) UI | `rulz/ui/` |

</details>

The face models come from the [OpenCV Model Zoo](https://github.com/opencv/opencv_zoo) and the expression model from the
[ONNX Model Zoo](https://github.com/onnx/models); see [models/README.md](models/README.md) for their licenses. Videos are
played with [Qt Multimedia](https://doc.qt.io/qt-6/qtmultimedia-index.html), which uses [FFmpeg](https://ffmpeg.org), and
read with OpenCV's FFmpeg support.

Libraries created before expressions or poses were added are analyzed once in the background on the next scan; people
assignments are kept.

## License

Open source under the [MIT License](LICENSE). The face, expression and pose models in `models/` keep their own licenses; see [models/README.md](models/README.md).

The RulZ name and logo are excluded from the MIT License; all rights reserved. If you fork or redistribute this
project, remove or replace the RulZ branding. See [LOGO-NOTICE.md](LOGO-NOTICE.md).
