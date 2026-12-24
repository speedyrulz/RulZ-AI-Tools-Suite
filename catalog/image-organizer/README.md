# RulZ Image Organizer

A Windows desktop photo organizer that works like Google Photos' People view: add folders to your
Library, and RulZ finds every photo, detects the faces in them, and groups them by person automatically.
You name people and fix any mistakes; your corrections are always kept.

Everything runs on your PC. No photos or face data ever leave your computer (the optional AI tagging sends
photos only to the AI server you choose, and asks before sending any to another computer).

**[Download](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases)** (or install it from the [RulZ AI Tools Suite](https://github.com/speedyrulz/RulZ-AI-Tools-Suite) launcher, under **Images**) · **[Wiki: guides, FAQ and troubleshooting](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Image-Organizer)**

| Dark (default) | Light |
| --- | --- |
| ![Photos timeline in dark mode](docs/screenshots/01-photos-dark.png) | ![Photos timeline in light mode](docs/screenshots/02-photos-light.png) |

![Photo viewer with the info panel](docs/screenshots/03-photo-viewer.png)

![Search filters for expression, head direction and pose](docs/screenshots/04-search-filters.png)

<sub>Screenshots show generated demo pictures, not real photos.</sub>

## Features

- **Library**: add any number of folders (subfolders included). Scans run in the background on startup,
  or when you click **Scan now** (F5). New, changed, deleted and *moved/renamed* photos are picked up;
  files moved or renamed within the same library folder keep their face tags (a move to another library
  folder in Explorer counts as a deletion plus a new photo; a move done inside RulZ with **Copy to folder…**
  below keeps names and tags across library folders). A photo whose file date changes but whose picture doesn't
  (a backup or copy tool, a clock change on a memory card) keeps its tags, and a folder that can't be read
  during a scan (access denied, a network drop) keeps its photos until it can be read again. A photo
  that can't be opened while it is being analyzed (a drive or share that went away) is tried again on the
  next scan, and the scan's closing message says how many are waiting.

  **Moved a whole folder?** (another drive letter, a new drive, a new name) Select it on the Library page and
  click **Find folder…**, then pick where it is now. RulZ compares the names and sizes of the files, and the
  content of a sample of them. It only reads at this step, shows how many photos it found, and changes the
  library when you click **Use this folder**. Your names, albums and favourites stay. It refuses a folder that
  is already in your library (or is inside or around a library folder), one with fewer than half of the photos,
  and one with other photos under the same names. Before the change it saves a small backup without face
  pictures in the `backups` folder of the data folder (the last 3 are kept). Photos that weren't found keep
  their names, and RulZ asks before it removes them.

  **Many files missing at once?** A scan does not remove them by itself. It keeps them when, in one library
  folder, at least 50 photos and more than 20% are missing, or at least 10 and more than half, or all of 10 or
  more. RulZ then asks, once per folder: **Find folder…**, **Remove them** (with a second confirmation) or
  **Not now**. Until you decide, the folder shows how many are missing and kept, and **Decide…** asks again.
  Kept photos whose files come back are picked up by a later scan. Smaller losses are removed as before. So the
  guard does not protect a few deleted or moved files.
- **Backup**: save your names, albums, favourites, tags and face pictures in one file, by hand or every week,
  and restore it. Your photos are not in it. See [Backup](#backup).
- **Photos**: a timeline of all photos grouped by month (by EXIF date taken, or the file date if there is
  none). Ctrl + mouse wheel zooms
  the grid. The grids work from the keyboard too: arrow keys, Home/End and Page Up/Down move, Enter opens,
  Space selects (Shift + arrows extends the selection), the Menu key or Shift+F10 opens the menu, and Esc
  clears the selection. Search by person, facial expression, head direction and body pose. Words in one
  comma-separated group describe one person:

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
  | `favourites` | photos you marked with the heart (a comma-separated term of its own) |
  | `album:Wedding`, `album:"Grandma's 90th"` | the photos in that album (use quotes when the name has more than one word) |
  | `Mom, album:Wedding, favourites` | Mom, in the Wedding album, and a favourite |
  | `Paris`, `France`, `Texas`, `Paris, Texas` | photos taken there (the place comes from the GPS position in the photo) |
  | `Mom Paris`, `Mom smiling in Paris 2019` | Mom, smiling, in Paris, in 2019 |
  | `place:Florence` | always the place, never a person or a tag of that name |

  Expressions: smiling, neutral, surprised, sad, angry, disgusted, scared, smirking (and "not smiling").
  Directions: facing camera, facing left/right, looking up/down, side profile, head tilted.
  Poses: standing, sitting, lying down, arms raised.
  The **Filters** button shows the same options as clickable chips; they apply to the people you searched
  for, or to anyone if the search box is empty. The photo viewer lists each face's expression, direction
  and pose. These are estimated automatically and won't always be right (a smirk may read as a smile, and
  up/down is less reliable than left/right). Standing and sitting are only decided when the person's ankles
  are in the photo, so head-and-shoulders and waist-up shots never get those; lying down and arms raised
  need only the upper body. Only people whose face was found are covered.
  **No people** in the same panel shows only photos in which no face was found (photos still waiting to be
  scanned don't show). **Leave out person…** hides every photo of the people you pick (as many as you like),
  whatever else you search for: search `Dad` and leave out Mom for the photos of Dad without her. Click a
  person's chip to bring their photos back. A photo where the person's face was not found, or was not matched
  to them, still shows.
  When a word could mean two things, the order is: text in quotes, then a person's full name, then dates,
  then `favourites` and `album:`, then a person's whole word, then places, then AI tags and Look for searches,
  then part of a name. So someone named June is found by `june`, while `June 2019` means the year 2019 and
  keeps June as the name; a tag called `2019` is only reached with quotes (`“2019”`). Expression words keep
  meaning expressions (`surprise` is not the town Surprise; use `place:Surprise`). When a person wins over a
  place you have photos from, a line under the search box says so (“Florence” is taken as a person), and
  `place:Florence` finds the place. Dates use your local time and need a date taken (or file
  date) on the photo. Years from 1800 to 2099 count; months can be written in full or with three letters.
  Dates before 1970 are read from the photo's date taken (an approximation for time zones back then); a
  date before 1901, as on a scan of an old print, counts as well. Photos added before 1.13.0 get such a date from
  the one background read described under [Duplicates](#duplicates); other photos analyzed before 1.9.0 keep
  their old dates until they are analyzed again.
- **On this day**: while the search box is empty, the Photos page can show a card of photos taken on
  today's date in earlier years (a few thumbnails per year, latest year first). Click a photo to open them
  in the viewer, **See all** to search `on this day`, or the close button to hide it until tomorrow. It only
  shows when there are such photos, and 29 February appears on 28 February in years without one.
- **Favourites**: the heart button in the viewer (or `H`), **Favourite** in the selection bar, or **Add to
  favourites** in a photo's right-click menu. Favourite photos wear a small heart in the grids; search them
  with `favourites`. A favourite stays with the photo when the file is edited, renamed or moved inside the
  library, or moved with Copy to folder; it does not survive a move in Explorer between library folders
  (RulZ sees a deletion plus a new photo), the same as names and tags.
- **Albums** (sidebar, between People and Places; Ctrl+3): your own collections of photos. **New album**, then add
  photos with **Add to album…** (the selection bar, a photo's right-click menu, or the viewer). Open an album
  to see its photos by month; **Remove from album**, **Use as cover**, rename or delete it there. Deleting an
  album never deletes photos: they stay on your PC and in your library. An album's name is unique,
  ignoring capitals and extra spaces. Search one with `album:Name`.
- **Places** (sidebar, between Albums and Library; Ctrl+4, and Ctrl+5 is Library): your photos by where they
  were taken, offline. RulZ reads the GPS position a phone or camera saved in the photo and files it under
  the nearest sizeable town, with a small lean towards bigger towns. The page lists countries (A to Z) with
  a tile for each town (its newest photo, the town and the photo count; a state is added when a country has
  two towns of one name, such as the two Springfields). A photo more than 50 km from any town goes under
  **Away from towns** in its country, and one more than 250 km from any town under **Far from any town**.
  Click a tile to see that place's photos by month; the selection bar and the right-click menu have
  Favourite, Add to album… and Copy to folder…. Clicking **Places** in the sidebar again goes back to the
  overview. The viewer's details name the place ("Paris, Île-de-France, France") as a link that opens it.
  You can search places by name (town, state or country, whole names, capitals and accents ignored): `usa`,
  `uk`, `holland` and a few more usual names work, and `new york` also finds New York City. Only places you
  have photos from count, and a town of 100,000 people or more also finds photos taken just outside it (the
  Las Vegas Strip is filed under Paradise, Heathrow under Feltham), while the tiles stay exact. The page says
  how many photos have no location (a phone stores it only when location is on for the camera, and messaging
  apps usually remove it) and how many are not read yet (a scan reads them). Limits: the country can be
  wrong close to a border; towns under 15,000 people (capitals excepted) are filed under a bigger one; names are the main
  names in GeoNames ("Munich", not "München"). Nothing is sent anywhere. The place list is a small file in
  `assets` (`places.tsv.gz`); if it is missing or damaged, the page says so and the rest of RulZ works as
  before. Place names: GeoNames (geonames.org), CC BY 4.0, reduced to capitals and towns with 15,000 people or more.
- **Duplicates** (Library ▸ **Find duplicates…**): finds photos you have more than once, identical files and
  photos that look alike, and sends the ones you tick to the Recycle Bin. Names, favourites and albums move to
  the photo that stays. See [Duplicates](#duplicates).
- **Copy to folder…**: select photos (the selection bar, or a photo's right-click menu) to copy them to a
  folder on your PC. Pick the folder with **Browse…** (it can make a new one). **Keep the originals where
  they are** is ticked by default; untick it to move the photos instead. RulZ never overwrites anything: if a
  name is taken, the new file becomes `photo (2).jpg`, `photo (3).jpg` and so on. It also gets a different
  name if a sidecar with its name (`photo.xmp`) is already there, or if another photo copied with it has the
  same name with another ending, so it never ends up with another picture's sidecar. A move into a library
  folder (or one of its subfolders) keeps the photo's names, faces and AI tags, unlike a move in Explorer,
  which RulZ sees as a deletion plus a new photo. A move to a folder outside your library takes the photo
  out of RulZ. A move to another drive copies first and removes the original only once the copy reads back
  identical. A copy never changes the original; if it lands in a library folder, the next scan adds it as
  a new photo. Photos that were skipped (a missing file, a move into the folder they are already in, or a
  move into a library folder of one that changed since the last scan) are listed when it finishes. The last folder and the tick box are
  remembered. Copy to folder takes only the photos: `.xmp` sidecars are never copied, moved or removed with
  them, so a moved photo's sidecar stays behind in the old folder.
- **Export training set…** (right-click a person on the People page, or **Export** on their page): one
  picture for each of their faces, saved as JPEG files for LoRA training in a folder you choose (by default a
  new folder named after them, beside the last one you exported to). **Crop**: *Face and shoulders* (a square
  around the face, about 2.2 times its size and a little lower, kept inside the photo) or *Whole photo* (once
  per photo, for their biggest face that is big enough). **Size**: the longest side, 1024 by default (768,
  1536 or the original); a picture is never enlarged. Tick **Only photos where they are the only person** or
  **Only faces you confirmed or tagged** to narrow it, and **Write a .txt with each image** for a text file
  (same name) with your trigger word, if you typed one, then the photo's AI tags (empty if there is neither).
  Captioning itself stays in the Training Captioner. Faces you marked "not a face" are never used and faces under 128 pixels on the photo
  are skipped. The dialog says "About N images" (counted the way the export will). The folder can't be inside
  a library folder (the copies would be scanned in as new photos): Export refuses it when you press it, the
  default is never inside one (otherwise `Documents\RulZ exports`), **Add folder…** on the Library page
  refuses a folder an export is writing to, and an export stops if its folder becomes part of the library
  while it runs. Files are named `Anna_0001.jpg`, quality 95, oriented, sRGB (transparent pictures on white)
  and without metadata; numbering carries on after files already in the folder and nothing is overwritten.
  It runs in the background with **Cancel** in the sidebar and ends with a summary of what was written, where
  (only when something was), and what was skipped and why. Your photos are never changed.
- Both exports leave out, and list, a photo whose file is missing, has changed since the last scan (scan
  first), or couldn't be read at the last scan: the faces RulZ knows may not belong to the file on disk.
- **Export for family tree…** (a named person's right-click menu, or **Export** on their page): copies their
  photos (the originals stay) into a folder, named `Anna_2019-06-02_IMG_1.jpg` (the date taken from the
  photo's EXIF when it is copied; `undated` when it has none), plus `portrait.jpg` (their profile photo, face
  and shoulders, up to 1024 pixels) and `photos.csv` (opens in Excel: file, date taken, original path, the
  other named people in the photo, albums). The list of photos, names and albums is read once at the start, so
  edits made while it copies don't mix in. Nothing is overwritten; a taken name becomes `... (2)`. The folder
  can be added to any family-tree program. It runs in the background with **Cancel** (a cancelled export makes
  no portrait; the CSV lists what was copied).
- **XMP sidecars**: a small `.xmp` file next to a photo (`photo.jpg` gets `photo.xmp`) with the names of the
  people in it and where their faces are, and a 5-star rating for favourites, so Lightroom, digiKam and others
  can read them. They are written only when you ask: **Write XMP sidecars…** in Library ▸ Other photo programs
  (the whole library), **Write XMP sidecars** in the Photos selection bar or a photo's right-click menu, and
  in a person's **Export** menu (their photos). It runs in the background with **Cancel** and ends with a
  summary. Photos themselves are never changed. The rule: RulZ replaces only a sidecar it wrote itself, and
  never deletes one. It remembers a fingerprint (SHA-256) of exactly what it wrote; a sidecar is replaced
  only while it still matches, checked again right before the file is replaced. A sidecar from another
  program, or one RulZ wrote that another program has changed since (Lightroom, digiKam, exiftool...), is
  left alone and counted. A new sidecar is only made where there is none, and never over one another program
  makes at the same moment. Links are never followed. A photo that no longer has a named person or a rating
  gets its own sidecar rewritten without them; nothing is removed, and no new sidecar is made for it. Left out
  and listed: a missing photo, one changed since the last scan or that couldn't be read then, a
  photo that is a link, and a photo with the same name as another picture or a video in its folder (`a.jpg` and
  `a.png`, a raw file such as `a.cr2`, or a Live Photo's `a.mov`, would share `a.xmp`). **Copy to folder**
  leaves a moved photo's sidecar behind in the old folder, and gives the photo a different name if a sidecar
  with its name is already in the new one.
- **Move to Recycle Bin…**: select photos on the Photos page or on a person's page (the bin button or **Delete…**
  in the bar, or right-click). RulZ asks first, then removes them the careful way described under [Duplicates](#duplicates): what
  can't go to the Recycle Bin (a network drive, a USB stick, a file that changed since the last scan) is skipped and
  listed. Their names, favourites and albums go with them. Undo in RulZ doesn't cover it; restore the files from the
  Recycle Bin and the next scan adds them again as new photos.
- **Drag photos into other apps**: drag a photo from the Photos page, a person's page, an album, a place or the viewer
  to Explorer, a chat or an editor. With several selected, dragging one of them takes them all. Other apps only get
  a copy; the photo stays where it is.
- **People**: automatic face groups. Click a group, then its name, to name it. Select several groups (hover → tick the
  circle) and **Merge** them, or use **Merge with…** on one person (both ask before merging; you can undo a
  merge with Ctrl+Z). Naming a group with an existing name offers to merge them. Hide people you
  don't care about. **Ungroup** dissolves a wrong group.
- **Select photos** on a person's **Photos** or **Timeline** tab, as on the Photos page: copy to a folder, favourite, add
  to an album, or **Delete…** (to the Recycle Bin). Right-click for the rest.
- **Often with** (on a person's page, once the person has a name): the people who share the most photos with
  them, with how many. Click one to search the photos with both. The **Timeline** tab shows their photos by
  year, and opening one from there marks their face in the viewer.
- **Corrections** (on a person's page):
  - **Faces** tab: select faces → **Not {name}**, **Move to…**, **Use as profile photo**, **Not a face**.
  - **Review suggestions** tab: unassigned faces that look like this person → **Yes** / **No**.
- **Photo viewer**: face boxes with names. Click any face to say who it is, confirm it, remove it from a
  person, or mark it "not a face". **Tag a face** (person+ icon) lets you drag a box around a face that
  wasn't detected. ← / → to browse, `F` toggles face boxes, `I` toggles info, `H` favourites the photo, Esc closes.
- **Face grouping sensitivity** (Library page): move towards *Stricter* if different people get mixed,
  towards *Looser* if one person is split into many groups, then **Apply and regroup**. Named people and
  manual corrections are never undone.
- **AI tagging and Look for** (optional, off until you set it up): a vision AI model on a server you choose
  (Ollama, LM Studio, llama.cpp, or the server you set up in the Rulz Training Captioner) tags photos in
  detail, and checks photos for anything you type, like `red sweater`. Results are kept, and the search box
  finds them. See [AI tagging and search](#ai-tagging-and-search-optional).
- **Dark or light**: dark is the default. The first launch asks which look you want (*Choose your look*);
  switch any time with the **Light mode / Dark mode** button at the bottom of the sidebar, in
  **Library ▸ Appearance**, or with Ctrl+Shift+L. The change applies immediately and is remembered.

  ![Choose your look](docs/screenshots/05-choose-your-look.png)
- Supports JPG, PNG, WebP, BMP, GIF, TIFF and HEIC/HEIF (iPhone) photos.

### Undo
- **Ctrl+Z** undoes your last change to people, faces, favourites or albums: a name, a merge, an ungroup,
  hiding someone, a profile photo, a face you moved, confirmed, said no to, tagged or removed, "not a face",
  a favourite, and albums made, renamed, deleted, filled or emptied, or given a cover. A text box you are
  typing in keeps Ctrl+Z for its own text.
- The **Undo** button at the bottom of the sidebar shows the last change; its arrow lists up to the last 50,
  and picking one undoes it and everything after it, newest first. After each change a short message at the
  bottom of the window offers **Undo** too.
- The last 50 changes are kept with your library, so they can still be undone after RulZ restarts. There is no
  redo.
- Scans, **Apply and regroup**, adding or removing library folders, AI tagging and Look for, and
  **Copy to folder**, **Move to Recycle Bin**, **Duplicates**, exports and XMP sidecars are not undone. **Apply and regroup**, removing a
  folder, moving photos to the Recycle Bin and updating RulZ clear the list, since older changes can no longer be undone
  safely after them; Undo waits while they run.
- **Remove them** for missing photos and restoring a backup are not undone either (a restore empties the list).
  **Find folder…** is not undone, but it keeps the list.
- RulZ checks first that nothing changed since: if a scan re-analyzed those photos, a face was grouped into a
  person you made, or a photo was removed, it says so and undoes nothing. That change and the ones before it
  are then taken off the list. Nothing is ever partly undone.
- The first time 1.10.0 opens a library made by an older version, it updates the library once for undo and
  keeps a copy of it as it was, `library-before-1.10.0.db`, next to `library.db`. That copy is never
  overwritten; if the update didn't finish the first time, the next try also keeps a fresh copy,
  `library-before-1.10.0-2.db`.
- A library can be open in one RulZ at a time: starting a second one says "RulZ Image Organizer is already
  open."

### Duplicates
Open it with **Find duplicates…** on the Library page. It has two lists:

- **Identical files**: files with the same content. All but one of each group are ticked. RulZ finds them by their size
  and a fingerprint, and compares the files completely before it moves one.
- **Look alike**: a smaller, recompressed or slightly brighter copy, or two shots in a row where little moved. Nothing
  is ticked: look at them first. Photos with almost no detail (a plain sky, a blank page) are left out, and so
  are turned or cropped copies. Of identical files only one is shown here, the one the other list suggests to keep.

Ticked photos go to the Recycle Bin when you press **Move to Recycle Bin…** and confirm. One photo of each
group always stays, the one marked **Keep**: RulZ suggests the one with the most pixels, then the one with the most of
your work on it (names, a favourite, albums). Right-click another one for **Keep this one instead**, or for **Not
duplicates**, after which those photos are never shown together again. A double click opens the group in the viewer.

**What moves to the photo that stays:**

| | Identical files | Look alike |
| --- | --- | --- |
| Favourite, albums (and being an album's cover) | yes | yes |
| Names you gave to faces, boxes you drew, "not a face", "not this person", profile photos | yes | no |
| AI tags and Look for answers, if the one that stays has none | yes | no |

If you made different choices about the same face in two identical files (two names, or a name on one and "not a face"
or "not this person" on the other), the photo is skipped and listed, so neither choice is lost. With look-alikes, a name
that is only on a removed photo goes with it; if they turn out to be identical files, they are treated as such.

**Nothing is deleted for good.** RulZ only uses the Recycle Bin, and checks for each photo that it really arrived
there. Until then it keeps a second name for the file (`.rulz-guard-…`, next to it), so a crash or a power cut can't lose
it: the next scan puts it right. If a photo left its folder and isn't proven to be in the Recycle Bin, it gets its
name back and the whole job stops. If another file has that name by then, the photo becomes `name (2)` and keeps its
names and albums. Undo in RulZ doesn't cover this; restore files from the Recycle Bin, and the
next scan adds them again as new photos.

**What is skipped, and listed when it finishes:**

- Photos on a network drive, a USB stick or a memory card, which have no Recycle Bin that RulZ can rely on, and
  photos on a drive formatted as exFAT or FAT32, where RulZ can't keep its second name for the file. They are
  shown, but can't be ticked. (A USB hard disk formatted as NTFS that Windows treats as a fixed drive works.)
- A photo that doesn't fit in the drive's Recycle Bin (Windows would delete older files in it to make room; RulZ
  leaves 5% of it free), or whose drive or PC is set to delete files at once.
- Read-only files, links, files that have a second name (hard links), files that are only in the cloud, and
  paths of 260 characters or more.
- A photo that is open in another program, is missing, or has changed since the last scan, or whose group's kept
  photo is. Identical files are compared byte by byte right before one goes. If another program puts a different file
  under the photo's name in that moment, RulZ keeps the photo (as `name (2)` if need be). Should Windows have taken
  the other file instead, the report says so, and you can restore it from the Recycle Bin.
- Photos you marked as **Not duplicates** in the meantime.

`.xmp` sidecars are never moved or removed, so a removed photo's sidecar stays in its folder.

To compare photos, and to read dates before 1901 and the place a photo was taken (kept in the library for a later
version), RulZ reads every photo added before 1.13.0 once more in the background, after a scan ("Reading photo
details…"). Until that is done, the Look alike list says how many are left.

### How corrections stick
- Faces you assign by hand are never moved automatically.
- Once you say a face is *not* someone, it will never be auto-assigned to them again, even if you say so
  while a scan is grouping faces.
- Faces from a dissolved group can still join existing people, but won't re-form the same group.
- A face you tag by hand stays, even on a photo the scan hasn't analyzed yet.
- When a photo file changes (an edit, or a rating or tags another program writes into it), it is analyzed
  again and your corrections move over to the same faces found again in the same places. Boxes you drew
  stay unless the picture was rotated, mirrored or cropped.

## Backup

The **Backup** card on the Library page saves your library in one zip file: names, albums, favourites, tags, face
pictures and the rest of what RulZ found out.

**What is not in it:**

- **Your photos and videos.** Keep a copy of those too.
- Thumbnails. After a restore they are made again from your photos.
- The AI API key, and the AI settings.
- The undo list, and the settings of this PC (the look, the window, the backup settings).

**Making backups**

1. Click **Choose folder…** and pick a folder, best on another drive. **Open** shows it.
2. Click **Back up now**. The file is named like `RulZ library backup 2026-12-24 1530.zip`. It is read back and
   checked before it gets that name, and it never overwrites another file. **Cancel** leaves nothing behind.
3. Tick **Back up every week** if you like (off by default). It runs only while RulZ is open. If it fails, you
   see a warning and the card says so.

**Keep the last** sets how many backups stay (1 to 50, 5 by default). After a new backup, older ones of this
library are deleted. Backups of another PC in the same folder are left alone.

**Restoring**

Click **Restore from backup…** and pick a backup. RulZ shows its date and how many photos and people it has, and
asks first. It checks the whole file, then restarts to finish. Your photos are not touched.

- **Your library as it is now is replaced.** It is kept in a folder named `before-restore-…` in the library data
  folder. RulZ never removes these folders, and they take space. Delete them yourself when you no longer need them.
- A backup made by a newer version of RulZ is refused. Update RulZ first.
- After the restore RulZ does not scan by itself. It shows how many photos of each folder it found. Choose
  **Find folder…** for a folder that moved (for example on a new PC), then **Scan now**. **Later** waits.
- Thumbnails are made again after the scan. **Pause** stops this, and it carries on later.
- `.xmp` sidecars that RulZ rewrote after that backup was made are left alone, as if another program had changed
  them.

**If the library is too damaged to open:** close RulZ. First copy your newest backup to another folder, so
that no new backup can replace it. Move `library.db` (and `library.db-wal` and
`library.db-shm`, if they are there) out of the data folder (`%LOCALAPPDATA%\RulZ Image Organizer`). Start RulZ
and use **Restore from backup…** right away.

## Videos

Videos in your library folders (`.mp4`, `.mov`, `.mkv`, `.avi`, `.webm`, `.mts` and the other usual types) are
listed with the photos, each with a picture, its date, and its length shown on a small play badge. The date is the
one the file itself records, or the file date if it records none.

- **Playing**: open a video like a photo. It shows its picture first and **never starts by itself**. Under it are
  play and pause, a position bar (click anywhere on it to go there; the stretches where the person you opened it for
  is on screen are marked), the time, mute and volume. At the end it stops on the last picture, and play starts it over.
  The sound plays on your default device; a video without sound, or a PC with no sound device, plays silently.
  Playing a video only uses the processor, never the graphics card. A video that can't be played shows why and an
  **Open with default app** button.
- **People in videos**: faces are looked for in videos too, after your photos are done. The info panel lists
  each time someone comes on screen, with the time they are on screen ("0:12 – 0:48"). Click a row to go to that
  moment, paused, with their face marked; the **more** button, a right-click, or the Menu key corrects who it is,
  as on a photo. On a person's page, a face from a video has a play badge and opens the video at that moment.
  The face boxes show only while the video is paused on the picture they were found in. **Tag a face** (drawing a
  box) and the AI buttons are for photos and are switched off for a video.
- **The switch**: **Library ▸ Videos ▸ Find people in videos** turns the face search on or off. Switched off,
  videos are still listed, shown and played; nobody is looked for in them. Switching it on starts a scan for the
  videos that wait.
- **How long it takes**: finding the people takes a while the first time. As a guide, on a desktop PC a 1080p video
  took about a tenth of its length (a 10-minute clip about 1 minute), and a 4K HEVC video as phones record it about half
  its length (a 10-minute clip about 5 minutes); more with many faces or on a slower PC. It runs after the photos, in
  the background, and **Pause** keeps its place: the scan carries on in the same video later. Listing a video and making its picture takes a second or two.
- **Left out**: the short clip an iPhone keeps beside each Live Photo (same name, `.mov`, a few seconds) is skipped,
  so you don't see every picture twice. **Send to Image Preparer**, **Write XMP sidecars**, the AI tagging and
  **Export training set** take photos only; with videos selected they leave them out and say how many. **Copy to
  folder…** copies and moves videos like photos.
- **Search**: the word `videos` finds only videos: `videos`, `Mom videos 2019`, `videos of Mom`, `Mom in videos`,
  `videos from 2019`. A photo search without that word finds photos and videos together.
- **Going back to 1.14.0**: the older version doesn't know videos. Opening the library there takes the videos out of
  it, with the names you gave people in them and their places in albums and favourites. Your video files and everything
  about your photos stay as they are. Scanning again in 2.0.0 lists the videos again.

Keys in the viewer, for a video:

| Key | What it does |
| --- | --- |
| Space | play or pause (a photo: next photo) |
| Left, Right, Page Up, Page Down | previous or next item, also after you clicked the position bar |
| `,` and `.` | 5 seconds back and forward |
| M | mute and unmute |
| Esc | close the viewer (the video stops and its file is let go of) |
| Enter on a person's row | go to where they appear |
| Menu key or Shift+F10 on a row | correct who it is |

## Send to the Image Preparer

With the RulZ AI Tools Suite launcher installed, the selection bar on **Photos** has a **Send to Image Preparer** button
beside **Copy to folder...**. It asks the launcher to open the selected photos in RulZ Image Preparer (they can be in
different folders). The launcher asks you first; nothing is moved or copied. Photos whose file is gone, and files the
launcher would refuse (a network path, a type Send to does not list), are left out, and the message says how many. After
**Export training set** finishes and something was written, its result box also has a **Send to Image Preparer**
button that sends the folder it was saved in. The button only shows while the launcher's
`%APPDATA%\RulZ AI Tools Suite\send` folder exists (`RULZ_SEND_DIR` names another one, or blank for none).

## AI tagging and search (optional)

A vision AI model can describe your photos in more detail than the face models, and check them for things
you name. It is off until you turn it on in **Library ▸ AI tagging and search**, and RulZ never sends a
photo anywhere while it is off.

**Choosing the server** (Library ▸ AI tagging and search):

| Option | What it uses |
| --- | --- |
| **Off** | Nothing (the default). |
| **My own server** | Any OpenAI-compatible server: Ollama (`http://127.0.0.1:11434/v1`), LM Studio (`http://127.0.0.1:1234/v1`), vLLM or a running llama-server. Type the model name or press **Load models**; it must be a vision model (for Ollama, for example `qwen2.5vl:7b` or `gemma3`, installed with `ollama pull qwen2.5vl:7b`). Several addresses separated by commas share the work. |
| **Training Captioner's server** | For power users who already set up the Rulz Training Captioner: RulZ reads its server settings (`%APPDATA%\RulzCaptioner\settings.json`, or `RULZ_CAPTIONER_DIR`) and never changes them. With an external server (Ollama, LM Studio…) it uses the same address and model. With the Captioner's llama.cpp setup it uses the Captioner's llama-server while that runs (one that is still loading its model is waited for), and otherwise starts its own copy on its own ports (from 8190), which closes with RulZ, with **Stop AI server**, or when you switch AI off or to another server. Two copies of the model need the VRAM twice. |

**Test connection** sends a small red test picture and checks that the model names its colour, so you know
it can see images. If the server is on another computer, the card says so in red, and RulZ asks before it
sends the first photo to each such server, every time it starts (so an address that changes, in the Training
Captioner too, is asked again).

**Tag photos with AI** (the **AI** button on the Photos page, the selection bar, a photo's right-click menu,
or **Tag with AI** in the viewer): the model lists what it sees in each photo, such as people and their
clothing, objects, places, weather, colours and the kind of picture. The tags show in the viewer's info
panel (click one to search for it), and the search box finds photos by any of their words: `sweater` finds
`red sweater`, and a trailing s doesn't matter (`dogs` finds `dog`).

**Look for something** (same places): type what to look for, for example `red sweater` (several things:
separate them with commas), and pick this photo, the selected photos, the photos shown, or all photos. The
model answers YES or NO for each photo. When you start it from the Photos page the matches show up there as
they are found. Searching for the same text later shows the results straight away.

**What is kept:** tags and YES/NO answers are stored in the library, so nothing is asked twice. Photos that
were already tagged or checked are skipped unless you tick **Tag again** / **Check again**. An edited photo
(a changed file) counts as not tagged or checked yet, a deleted photo takes its results with it, and
**Forget the selected search** (in the Look for dialog) or **Clear AI results…** (Library) remove them.
Answers that can't be read (neither YES nor NO, a hedge like "not sure" or "yes, maybe", or a reply cut off at the token
limit) and failed requests are not kept, so the next run asks again. When everything was checked before,
the dialog's button reads **Show results** and nothing is sent (and no llama-server is started).

If an AI server doesn't accept the connection within 10 seconds (asleep, firewalled, gone), RulZ counts it as
down: with several addresses the others take over its photos, and when none answers the job stops.

**Search** finds AI results with the same box as people and expressions. Someone's full name, and groups
made only of expressions, directions or poses (`smiling`), still mean what they did. Other words are looked
up in the Look for searches and AI tags, as written (`woman in red dress`), before part of a name: `car` finds
the tag "car", not Carl (`carl` still finds Carl). `Mom, red sweater` finds photos with Mom where the AI found
a red sweater. Text in quotes, like `“smiling”`, means only the AI's results for exactly that text; RulZ uses
quotes itself when it shows Look for results or when you click a tag. For a Look for search, a NO answer
beats a tag with the same words. A saved search is used whole even when it contains "and" (`salt and
pepper`). A Look for over all photos or the photos shown fills the search box; one over one photo or a
selection leaves it alone, and **Show results** in the sidebar shows the matches.

**Advanced…** holds the instructions (system prompts) and questions RulZ sends, the token limits, the
temperature, the image size sent (1024 px), requests at a time, the reply timeout, thinking on/off and
the port for RulZ's own llama-server. The page is locked until you tick *I understand*, and saving asks
again, because RulZ reads the replies by their format: tagging must reply with a comma-separated list and
Look for with a reply that starts with YES or NO. `{query}` in the Look for question is replaced by what you
look for. **Restore defaults** puts the built-in prompts back; prompts you never edited follow improvements
in later versions. Results saved before a change stay as they are.

Only one AI job runs at a time; its progress shows in the sidebar with **Stop** (requests already sent
finish first, and everything found so far is kept). It can run while a library scan runs. Model output and
llama-server messages go to `ai.log` in the library data folder.

## Running

**Packaged app:** run `dist\RulZ Image Organizer\RulZ Image Organizer.exe` (the whole folder must stay
together; you can copy it anywhere and pin the .exe to Start/taskbar).

**From source:**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
```

**Build the .exe:** `powershell -ExecutionPolicy Bypass -File .\build.ps1` (add `-Test` to run the tests
first; GitHub Actions always does).

Library data (database, thumbnails, face crops, AI results) lives in `%LOCALAPPDATA%\RulZ Image Organizer`.
Your preferences (theme, window size) are kept there too, in `settings.ini`, the AI settings in
`ai_settings.json` (a broken file is set aside as `ai_settings.bad-<time>.json`), and AI messages in `ai.log`.
The folder can also hold `backups` (made by **Find folder…**) and `before-restore-…` folders (your library from
before a restore). RulZ never removes the latter, and they take space.
Set `RULZ_DATA_DIR` to use a different location, and `RULZ_THEME=light|dark` to force a theme for that run.

## How it works

| Part | File |
| --- | --- |
| Face detection: OpenCV **YuNet** (`models/face_detection_yunet_2023mar.onnx`) | `rulz/faces.py` |
| Face recognition: OpenCV **SFace** 128-d embeddings (`models/face_recognition_sface_2021dec.onnx`) | `rulz/faces.py` |
| Expressions: **FER+** emotion model (`models/emotion-ferplus-8.onnx`) on the aligned face crop | `rulz/faces.py` |
| Head direction: yaw/pitch/roll from the 5 face landmarks; search vocabulary | `rulz/attributes.py`, `rulz/search.py` |
| Body pose: MediaPipe **BlazePose** person detector + 33 body landmarks, run around each face; joint-angle rules | `rulz/body.py` |
| Grouping: match to existing people (centroid + nearest face), then link remaining faces into new groups | `rulz/clustering.py` |
| Scanning, thumbnails, moved-file detection, the guard for many missing files | `rulz/scanner.py`, `rulz/imaging.py` |
| Find folder… (a library folder that moved) | `rulz/relocate.py` |
| Backup and restore | `rulz/backup.py` |
| Making thumbnails and face pictures again after a restore | `rulz/rebuild.py` |
| AI tagging and Look for: settings and prompts, OpenAI-compatible requests, background jobs, llama-server for the Training Captioner's llama.cpp setup | `rulz/ai/` |
| Finding duplicates (content, perceptual hashes) and moving your work to the photo that stays | `rulz/duplicates.py` |
| The Recycle Bin (Windows' own file operation, checked for each file) | `rulz/recycle.py` |
| SQLite storage (WAL) | `rulz/db.py` |
| Qt (PySide6) UI | `rulz/ui/` |

The face models come from the [OpenCV Model Zoo](https://github.com/opencv/opencv_zoo) and the expression
model from the [ONNX Model Zoo](https://github.com/onnx/models); see [models/README.md](models/README.md)
for their licenses. Videos are played with [Qt Multimedia](https://doc.qt.io/qt-6/qtmultimedia-index.html), which uses
[FFmpeg](https://ffmpeg.org), and read with OpenCV's FFmpeg support. Libraries created before
expressions or poses were added are analyzed once in the background on the next scan; people assignments
are kept.

## License

Open source under the [MIT License](LICENSE). The face, expression and pose models in `models/` keep their own licenses; see [models/README.md](models/README.md).

The RulZ name and logo are excluded from the MIT License; all rights reserved. If you fork or redistribute this
project, remove or replace the RulZ branding. See [LOGO-NOTICE.md](LOGO-NOTICE.md).
