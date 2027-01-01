# Library and Scanning

The **Library** page controls which folders RulZ watches and how it groups faces. A line under **Scan now** counts your photos, faces and people.

![Library page](images/image-organizer/library-dark.jpg)

Further down the page:

- **Videos**: find people in videos or not, see [[Videos|Image-Organizer-Videos]]
- **Duplicates**: see [[Duplicates|Image-Organizer-Duplicates]]
- **Face grouping**: see [Face grouping sensitivity](#face-grouping-sensitivity)
- **Other photo programs**: write [[XMP sidecars|Image-Organizer-Exports-and-Sidecars#xmp-sidecars]]
- **AI tagging and search**: see [[AI tagging and search|Image-Organizer-AI-Tagging-and-Search]]
- **Appearance**: see [[Appearance|Image-Organizer-Appearance]]
- **About**: the version and the [data folder](#where-your-data-lives)

## Folders
- **Add folder...** adds a folder and everything inside it. Adding a folder that is already covered by another one is refused; adding a parent folder absorbs its sub-folders.
- **Remove from library** stops showing a folder's photos and deletes RulZ's face tags for them. **The files on your PC are never deleted.** It runs in the background (the folder shows **Removing…**); a scan that is running stops first and carries on with your other folders afterwards.
- Double-click a folder (or select it and click **Open**) to open it in Explorer.
- Each folder shows how many photos it holds, or **folder not found** if it isn't there right now.
- **Find folder...** tells RulZ that a folder is somewhere else now (see below).
- Files and folders whose names start with `.` or `$` are skipped, and so are RulZ's own thumbnails if its data folder is inside a library folder.

RulZ never edits your photos and never deletes them for good. It sends photos to the Recycle Bin only when you ask, with **Move to Recycle Bin...** (below) or under [[Duplicates|Image-Organizer-Duplicates]], and only copies or moves them when you ask with **Copy to folder...** (below) or an [[export|Image-Organizer-Exports-and-Sidecars]]. It adds `.xmp` files next to them only when you ask for [[sidecars|Image-Organizer-Exports-and-Sidecars#xmp-sidecars]].

## A folder moved

Another drive letter, a new drive or a new name? Don't add it as a new folder. Select the old one, click **Find folder...** and pick where it is now.

1. RulZ compares the names and sizes of the files, and the content of a sample of them. If a sampled file differs, it compares all of them. It only reads.
2. It shows how many photos it found, and some names of the missing ones.
3. Click **Use this folder**. Your names, albums and favourites stay.

RulZ refuses a folder that is already in your library (or is inside or around a library folder), one with fewer than half of the photos, and one where less than 95% of the compared files are the same photos.

Before the change it saves a small [[backup|Image-Organizer-Backup-and-Restore]] without face pictures in the `backups` folder of the data folder, and keeps the last 3. If that backup can't be saved, nothing changes.

Photos that weren't found keep their names, and RulZ asks before it removes them, however few they are.

## Many photos are missing

A scan does not remove a large loss by itself. In one library folder, it keeps the missing photos when:

- at least 50 are missing and that is more than 20% of the folder, or
- at least 10 are missing and that is more than half of the folder, or
- all of them are missing, and there are 10 or more.

RulZ then shows **Photos are missing**:

- **Find folder...** if the folder moved.
- **Remove them** removes their names, albums and favourites for good, after a second confirmation. Undo does not bring them back.
- **Not now** (or Esc) keeps them. RulZ asks again by itself only if more go missing. The folder shows how many are missing and kept, and **Decide...** asks again.

Kept photos whose files come back are picked up by a later scan. If another picture now has the name of a kept photo, it is added as a new photo. An edited copy of the kept photo takes its place.

**The limits:** smaller losses are removed as before. The guard does not protect a few deleted or moved files. It is not a backup: see [[Backup and Restore|Image-Organizer-Backup-and-Restore]].

## Copy or move photos to a folder

On the **Photos** page, select photos (tick their circles, or Shift-click a range) and click **Copy to folder...** in the bar above the grid. A photo's right-click menu has it too: it acts on the selection if that photo is selected, otherwise on that one photo.

- Pick the folder with **Browse...**; Windows' folder picker can make a new folder.
- **Keep the originals where they are** is ticked by default, so the photos are copied. Untick it to move them; the button then says **Move 12 photos** instead of **Copy 12 photos**. The folder and the tick box are remembered.
- **Nothing is ever overwritten.** If a name is taken, the new file becomes `photo (2).jpg`, `photo (3).jpg` and so on. The same happens if a sidecar with the photo's name (`photo.xmp`) is already there.
- **Sidecars stay behind.** Only the photo is copied or moved, never its `.xmp` file.
- **Copies** keep their file dates and never change the original. A copy that lands in a library folder is added as a new photo by the scan that follows (its faces are found again; names are not copied over).
- **Moves into a library folder** (or any folder inside one) keep the photo's names, faces and AI tags. A move done in Explorer between two library folders loses them, so use **Copy to folder...** for that.
- **Moves to a folder outside your library** take the photo out of RulZ (the file itself is moved, not deleted).
- **Moves to another drive** copy first and remove the original only once the copy reads back identical, byte for byte. If the original can't be removed (another program has it open), both files are kept and RulZ tells you.
- A running scan pauses while photos are copied and carries on afterwards. Closing RulZ stops a copy after the photo it is working on; nothing is left half-copied.
- Photos that were skipped (a missing file, a move into the folder it is already in, a move into a library folder of a photo that changed since the last scan, an error) are listed with the reason when it finishes.

## Move photos to the Recycle Bin

Since 2.3.0. Select photos on the **Photos** page or on a [[person's page|Image-Organizer-People-and-Corrections#select-photos-of-a-person]] and press the bin button (**Delete...** on a person's page) in the bar, or right-click a photo and choose **Move to Recycle Bin...**. RulZ says how many photos it is about and asks first.

- RulZ checks for each file that it really arrived in the Recycle Bin, as it does for [[duplicates|Image-Organizer-Duplicates]].
- The photo's names, albums, favourite and AI tags are forgotten. A person whose photos are all gone disappears from the People page.
- [[Undo|Image-Organizer-Undo]] doesn't cover this, and it clears the undo list. To get a photo back, restore it from the Recycle Bin; the next scan adds it as a new photo.
- Skipped and listed: files on a network drive, a USB stick or a memory card (they have no Recycle Bin RulZ can rely on), files that changed since the last scan, and files that don't fit in the Recycle Bin.
- An `.xmp` sidecar next to the photo stays.

## When scanning happens

Every time the app starts, when you add a folder, and when you press **Scan now** (F5). Each scan notices new and edited photos and other changes on disk.

<details>
<summary>More details</summary>

- Automatically every time the app starts.
- When you add a folder.
- When you click **Scan now** (or press `F5`), for example after copying in new photos.

Each scan notices:

| Change on disk | What RulZ does |
| --- | --- |
| New photo | Detects its faces, adds it to the timeline |
| Edited photo (including a rating or tags another program writes into the file) | Finds its faces again. Your corrections move over to the same faces found in the same places: names, "not this person", "not a face" and profile photos. Faces you tagged by hand stay unless the picture was rotated, mirrored or cropped. |
| Only the file date changed (a backup or copy tool, a clock change on a memory card) | Nothing: the picture is the same, so its faces and tags stay as they are. (BMP and TIFF files are analyzed again to be safe, keeping your corrections as for an edited photo.) |
| Deleted photo | Removes it from the library. If very many are missing at once, keeps them and [asks first](#many-photos-are-missing). |
| Moved or renamed photo (inside the same library folder) | Recognizes it as the same photo and **keeps its face tags**, duplicate copies included, also when photos swap names or are renumbered. A photo moved in Explorer to a different library folder counts as deleted and new; one moved with **Copy to folder...** keeps its tags. |
| Folder missing (drive unplugged) | Leaves everything as it is until the folder is back. If it moved, use **Find folder...**. |
| Folder or file that can't be read right now (access denied, network drop) | Keeps its photos and tags, and looks again on the next scan |
| Photo that can't be opened while it is analyzed (the drive or share went away mid-scan) | Stays waiting and is tried again on the next scan; the scan's closing message says how many are waiting |

Scanning runs in the background and you can **Pause** it (the button shows while a scan runs). A paused or interrupted scan continues where it left off next time. An export or copy you already confirmed still runs.

</details>

## What is analyzed for each photo
1. A thumbnail is saved to speed up browsing.
2. Faces are found and each gets a numeric "fingerprint" used to group the same person.
3. For each face: expression, head direction and, when enough of the body is visible, body pose ([[How It Works|Image-Organizer-How-It-Works]]).
4. Photos are dated from the camera's EXIF date taken, or the file date if there is none.

Videos get a picture, their date and length, and then the people in them, after all photos are done. See [[Videos|Image-Organizer-Videos]].

## Face grouping sensitivity
This slider sets how similar two faces must be to count as the same person. It goes from 0.30 (**Looser**) to 0.55 (**Stricter**); the default is 0.40, and the value is shown under the slider as **Match threshold**.

- Different people end up in one group: move towards **Stricter**.
- One person is split into many groups: move towards **Looser**.

The new setting is saved straight away and used whenever faces are grouped from then on, for example during the next scan. Click **Apply and regroup** to rebuild the **unnamed** groups with it now (it is greyed out while a scan runs). Named people, groups you merged, hid or split, and all of your manual corrections are kept. **Reset to default** puts the slider back to 0.40.

## Where your data lives
`%LOCALAPPDATA%\RulZ Image Organizer` holds the library database (`library.db`), thumbnails, face crops, your preferences (`settings.ini`) and, if you use AI tagging, `ai_settings.json` and `ai.log` (see [[AI tagging and search|Image-Organizer-AI-Tagging-and-Search]]). The **About** box at the bottom of the Library page shows the app's version and this folder, with an **Open** button for it.

It can also hold a `backups` folder (made by **Find folder...**) and `before-restore-...` folders (your library from before a restore). RulZ never removes the `before-restore-...` folders, and they take space. To start completely fresh, close the app and delete the data folder. This also deletes what is in those folders. Your photos are not affected.

Advanced: set the environment variable `RULZ_DATA_DIR` to keep the data somewhere else.
