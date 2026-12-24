# FAQ and Troubleshooting

## Privacy and safety

**Do my photos or faces get uploaded anywhere?**
No. Everything is analyzed on your PC and stored in a local folder. The app doesn't need an internet connection.

The one exception is the optional [[AI tagging and search|Image-Organizer-AI-Tagging-and-Search]], which is off by default:

- Once you turn it on, photos go to the AI server you chose (usually one on your own PC).
- RulZ asks first before sending any to a server on another computer.

**Will RulZ change my photos?**
No, not unless you ask. It never edits your photos and never deletes them for good, not even when you remove a folder from the Library. What it does when you ask:

- **Recycle Bin:** only photos you tick under [[Duplicates|Image-Organizer-Duplicates]], or select and choose **Move to Recycle Bin...** for, and only after you confirm.
- **Copies and moves:** only with **Copy to folder...** or an export. A photo is never overwritten.
- **[[XMP sidecars|Image-Organizer-Exports-and-Sidecars#xmp-sidecars]]:** small `.xmp` files next to your photos. Later it replaces only the ones it wrote itself.

**Where is my data, and how do I reset it?**
In `%LOCALAPPDATA%\RulZ Image Organizer` (Library page, **About** box, **Open**). Close the app and delete that folder to start fresh. Your photos are untouched. To keep your names, [[make a backup|Image-Organizer-Backup-and-Restore]] in another folder first.

## Installing

**Windows says "Windows protected your PC".**
The app isn't code-signed (a certificate costs money). Click **More info**, then **Run anyway**.

**The app won't start or closes immediately.**
Make sure you unzipped the whole folder (don't run the .exe from inside the zip) and that you're on 64-bit Windows 10 or 11. Antivirus tools sometimes quarantine unsigned apps; allow the folder if so.

**It says "RulZ couldn't open your library".**
The library file may be damaged, or its drive may be full or read-only. Your photos are not affected. If RulZ can tell that the file is damaged, it offers **Restore from backup...** instead (see [below](#backup-and-restore)).

1. Check the drive's free space.
2. If you have a copy of `library.db`, put it back.
3. To start with an empty library, move `library.db` (and `library.db-wal` and `library.db-shm`, if they are there) out of the data folder and start RulZ again.

**It says "Couldn't save the change".**
The drive with the data folder is full, read-only or failing, so your change wasn't saved. Free some space and make the change again.

## Scanning

The first scan takes a while (about 5 to 10 photos a second); later scans only look at what changed.

<details>
<summary>Show the questions</summary>

**The first scan is slow.**
Roughly 5 to 10 photos per second depending on your PC, so 10,000 photos take 20 to 30 minutes. You can use the app meanwhile; people and photos appear as they're found. Later scans only look at new and changed photos.

**New photos don't show up.**
Click **Scan now** (`F5`) on the Library page. Also check the folder is listed there, and that the drive is connected.

**Finding people in videos takes very long.**
It is slow the first time, above all for 4K videos. It runs after your photos, can be paused, and carries on where it stopped. To turn it off, untick **Find people in videos** on the Library page. See [[Videos|Image-Organizer-Videos]].

**A video can't be played.**
RulZ shows the reason and an **Open with default app** button. The video file itself is not changed.

**An export window says it is checking the folder.**
The folder is on a network drive that is slow or switched off. You can wait, choose another folder with **Browse...**, or cancel.

**A photo shows a gray box instead of a picture.**
It couldn't be read (corrupt, or an unsupported format). Other photos are not affected.

**I moved or renamed photos; did I lose my tags?**
No, as long as they stay inside the same library folder: RulZ recognizes moved and renamed files and keeps their faces and names. A photo moved in Explorer into a different library folder is treated as a new photo. To move photos between library folders and keep their tags, use **Copy to folder...** on the Photos page with **Keep the originals where they are** unticked.

**I moved a whole folder, or its drive letter changed.**
Select the folder on the Library page and click **Find folder...**. Don't add it as a new folder. See [Library and Scanning](Image-Organizer-Library-and-Scanning#a-folder-moved).

**RulZ says photos are missing.**
Many files of one folder are gone, so the scan kept their names, albums and favourites. Choose **Find folder...** if the folder moved, **Remove them** to drop them for good, or **Not now**. Files that come back are picked up by a later scan. Only large losses are kept like this; smaller ones are removed as before. See [the exact limits](Image-Organizer-Library-and-Scanning#many-photos-are-missing).

**I edited a photo (or rated it in Explorer); are its tags gone?**
No. It is analyzed again, and your names and corrections move over to the same faces found in the same places. Boxes you drew stay unless the picture was rotated, mirrored or cropped. See [Library and Scanning](Image-Organizer-Library-and-Scanning#when-scanning-happens).

**It says "Library is busy".**
RulZ was saving scan results at the moment you made a change, so your change wasn't saved. Try again in a moment.

**It says "Library changed".**
A scan or a regroup changed that person or face just before your change, so your change wasn't saved. The page (or the viewer) shows the current state; make the change again.

**The window says "Finishing…" when I close it.**
A scan was running. RulZ waits for the current step to be saved, usually a second or two, and then closes by itself. The scan carries on next time.

</details>

## Backup and restore

**Are my photos in the backup?**
No. It has your names, albums, favourites, tags and face pictures. Keep a copy of your photos too. Thumbnails and the AI API key are not in it either.

**RulZ says "Your library is damaged".**
Click **Restore from backup...**, pick a backup and confirm with **Restore**. The damaged library is kept in a `before-restore-...` folder. With no backup, see [The library is damaged](Image-Organizer-Backup-and-Restore#the-library-is-damaged).

**It refuses my backup as newer.**
It was made by a newer version of RulZ. Update RulZ, then restore it.

**What are the `before-restore-...` folders?**
Your library as it was before a restore. RulZ never removes them, and they take space. Delete them yourself when you no longer need them.

**After a restore, some `.xmp` sidecars are not updated.**
Sidecars that RulZ rewrote after that backup are left alone, as if another program had changed them.

## People

**No people appear.**
A group needs the same face in at least two photos. People who appear once stay unassigned. You can name them under **Unsorted faces** on the People page. Also check **Show hidden people**.

**Two different people are in one group.**
Open the person, go to **Faces**, select the wrong ones and use **Not {name}** or **Move to...**. **Least alike first** puts the likely wrong ones at the top. If there are many, use [**Split...**](Image-Organizer-People-and-Corrections#split-a-person). If it keeps happening, move the sensitivity slider on the Library page towards **Stricter** and click **Apply and regroup**.

**One person is split into several groups.**
Select the groups on the People page and click **Merge**, or move the slider towards **Looser**. The **Same person?** card also asks about groups that look alike.

**I marked a face "not a face" by mistake.**
Open **Unsorted faces** on the People page, switch to **Not faces**, select it and click **This is a face**.

**I answered "No" to "Same person?" by mistake.**
Press `Ctrl+Z`. Later, you can still select the two people and **Merge** them.

**The "Same person?" card is gone.**
Its close button hides it until RulZ restarts. It also only shows when RulZ has two people to ask about.

**A face was missed.**
Use **Tag a face** in the [[Photo Viewer|Image-Organizer-Photo-Viewer]] and drag a box around it.

**Will "Apply and regroup" delete my names?**
No. It only rebuilds unnamed groups that you haven't merged, hidden or split. Names, merged, hidden and split groups and manual corrections are kept.

## Names from other programs

**Can I bring over the names from Picasa, Lightroom, digiKam or Windows Live Photo Gallery?**
Yes, with **Library**, **Other photo programs**, **Import names...** RulZ only reads the files. See [[Exports and Sidecars|Image-Organizer-Exports-and-Sidecars#import-names]].

**It found no names.**
The program may keep them only in its own database. Tell it to save them to the files, then try again. Keep the `.xmp` and `.picasa.ini` files beside their photos, inside your library folders.

**Some names have faces "without a matching face".**
RulZ only names faces it found itself. You can add a missed face with **Tag a face** in the [[Photo Viewer|Image-Organizer-Photo-Viewer]].

**The import gave someone the wrong name.**
Press `Ctrl+Z` to undo the whole import. Or correct single faces on the person's page.

## Search

**Searching a name finds nothing.**
Searches use the names you gave on the People page, and the page says "No one named ..." when there's no match. Name the group first. See [[Search and Filters|Image-Organizer-Search-and-Filters]].

**A pose search misses people.**
Standing and sitting are only decided when the person's legs are visible, so close-ups and waist-up shots have none. In photos with many faces, only the 12 largest get a pose.

**An expression looks wrong.**
Expressions are estimates. You can see what RulZ decided for each face in the viewer.

## Dates and ages

**A photo has the wrong date.**
Choose **Change date...** and give the right day, month or year. See [[Photo Viewer|Image-Organizer-Photo-Viewer#change-the-date]]. Your file is not changed.

**My camera's clock was wrong for a whole trip.**
Select those photos, choose **Change date...**, then **Shift**.

**What does "file date" mean?**
RulZ has no date taken for this photo, only the date of the file on your disk. That date is often wrong. Right after an update it can also mean that RulZ has not read the file yet (**Reading dates...**).

**Do other programs see my new date?**
No. It is only kept in RulZ. It is used in the file names and list of **Export for family tree...**.

**No age is shown.**
The person needs a name and a [[birthday|Image-Organizer-People-and-Corrections#birthdays-and-ages]], and the photo needs a date you gave or a date inside the file.

## Viewing

**How do I zoom into a photo?**
Turn the mouse wheel, press `+` and `-`, or double-click. `0` fits it again. Videos can't be zoomed. See [[Photo Viewer|Image-Organizer-Photo-Viewer#zoom]].

**I can't drag the photo out of the viewer.**
While zoomed in, a drag moves around the photo. Press `0`, then drag it out.

**The slideshow skips my videos.**
That is the default. Switch **Videos** on in the slideshow's bar. Move the mouse to see the bar.

**How do I get out of full screen?**
Press `F11`. On the main pages `Esc` works too, after it has cleared any selection. In a slideshow, `Esc` or `F11` closes it.

## Other

**Can I use RulZ on Mac or Linux?**
It is built for Windows. The source is Python and may run elsewhere, but only Windows is tested.

**I found a bug or have an idea.**
Please [open an issue](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/issues). Don't attach private photos.
