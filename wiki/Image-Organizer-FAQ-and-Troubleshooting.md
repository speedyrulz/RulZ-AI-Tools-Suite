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
In `%LOCALAPPDATA%\RulZ Image Organizer` (Library page, **About** box, **Open**). Close the app and delete that folder to start fresh. Your photos are untouched.

## Installing

**Windows says "Windows protected your PC".**
The app isn't code-signed (a certificate costs money). Click **More info**, then **Run anyway**.

**The app won't start or closes immediately.**
Make sure you unzipped the whole folder (don't run the .exe from inside the zip) and that you're on 64-bit Windows 10 or 11. Antivirus tools sometimes quarantine unsigned apps; allow the folder if so.

**It says "RulZ couldn't open your library".**
The library file may be damaged, or its drive may be full or read-only. Your photos are not affected.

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

**I edited a photo (or rated it in Explorer); are its tags gone?**
No. It is analyzed again, and your names and corrections move over to the same faces found in the same places. Boxes you drew stay unless the picture was rotated, mirrored or cropped. See [Library and Scanning](Image-Organizer-Library-and-Scanning#when-scanning-happens).

**It says "Library is busy".**
RulZ was saving scan results at the moment you made a change, so your change wasn't saved. Try again in a moment.

**It says "Library changed".**
A scan or a regroup changed that person or face just before your change, so your change wasn't saved. The page (or the viewer) shows the current state; make the change again.

**The window says "Finishing…" when I close it.**
A scan was running. RulZ waits for the current step to be saved, usually a second or two, and then closes by itself. The scan carries on next time.

</details>

## People

**No people appear.**
A group needs the same face in at least two photos. People who appear once stay unassigned. Also check **Show hidden people**.

**Two different people are in one group.**
Open the person, go to **Faces**, select the wrong ones and use **Not {name}** or **Move to...**. If it keeps happening, move the sensitivity slider on the Library page towards **Stricter** and click **Apply and regroup**.

**One person is split into several groups.**
Select the groups on the People page and click **Merge**, or move the slider towards **Looser**.

**A face was missed.**
Use **Tag a face** in the [[Photo Viewer|Image-Organizer-Photo-Viewer]] and drag a box around it.

**Will "Apply and regroup" delete my names?**
No. It only rebuilds unnamed groups that you haven't merged or hidden. Names, merged and hidden groups and manual corrections are kept.

## Search

**Searching a name finds nothing.**
Searches use the names you gave on the People page, and the page says "No one named ..." when there's no match. Name the group first. See [[Search and Filters|Image-Organizer-Search-and-Filters]].

**A pose search misses people.**
Standing and sitting are only decided when the person's legs are visible, so close-ups and waist-up shots have none. In photos with many faces, only the 12 largest get a pose.

**An expression looks wrong.**
Expressions are estimates. You can see what RulZ decided for each face in the viewer.

## Other

**Can I use RulZ on Mac or Linux?**
It is built for Windows. The source is Python and may run elsewhere, but only Windows is tested.

**I found a bug or have an idea.**
Please [open an issue](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/issues). Don't attach private photos.
