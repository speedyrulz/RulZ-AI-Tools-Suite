# Duplicates

Since 1.13.0, RulZ Image Organizer can find photos you have more than once and send the extra ones to the Windows Recycle Bin. Open it with **Find duplicates...** on the Library page.

## The two lists

- **Identical files** have the same content. All but one of each group are ticked. RulZ finds them by size and a fingerprint (a short check of part of the file), and compares the files completely before it moves one.
- **Look alike** shows smaller, recompressed or slightly brighter copies, and two shots in a row where little moved. Nothing is ticked, so look at them first. Photos with almost no detail (a plain sky, a blank page) and turned or cropped copies are not found. A set of identical files shows here as one photo.

## Remove duplicates

1. Tick the photos that can go. One photo of each group always stays, the one marked **Keep**. RulZ suggests the one with the most pixels, then the one with the most of your work on it.
2. To keep a different photo, right-click it and choose **Keep this one instead**. Double-click a photo to see the group in the viewer.
3. If photos belong apart, right-click one and choose **Not duplicates**. They are never shown together again.
4. Press **Move to Recycle Bin...** and confirm. When it finishes, RulZ lists every photo it skipped and why.

## What moves to the photo that stays

| Your work | Identical files | Look alike |
| --- | --- | --- |
| Favourite, albums, album cover | Yes | Yes |
| A [[date you gave|Image-Organizer-Photo-Viewer#change-the-date]], if the photo that stays has none of yours | Yes | Yes |
| Names, boxes you drew, "not a face", "not this person", "not the same person", profile photos | Yes | No |
| AI tags and **Look for** answers, if the photo that stays has none | Yes | No |

- If you made different choices about the same face in two identical files, RulZ skips that photo, so neither choice is lost.
- With look-alikes, a name that is only on the removed photo goes with it.
- If both photos have a date from you and the two differ, the photo that stays keeps its own. The result says how many had another date.
- `.xmp` sidecars are never moved or removed. A removed photo's sidecar stays in its folder.

## How your photos are protected

- RulZ only uses the Recycle Bin, and checks for each photo that it really arrived there.
- Until then it keeps a second name for the file next to it (`.rulz-guard-...`). After a crash or power cut, the next scan puts the photo back.
- If a photo left its folder and isn't proven to be in the Recycle Bin, it gets its name back and the job stops. If another file has that name by then, the photo becomes `name (2)` and keeps its names and albums.
- [[Undo|Image-Organizer-Undo]] doesn't cover this, and removing duplicates clears the undo list. To get a photo back, restore it from the Recycle Bin. The next scan adds it as a new photo.

## What is skipped

- Photos on network drives, USB sticks and memory cards, and on drives formatted as exFAT or FAT32. They are shown but can't be ticked. A USB hard disk formatted as NTFS works if Windows treats it as a fixed drive.
- Photos that don't fit in the drive's Recycle Bin. RulZ leaves 5% of it free, so Windows doesn't delete older files to make room.
- Photos on a drive or PC that is set to delete files at once.
- Read-only files, links, files with a second name (hard links), files that are only in the cloud, and paths of 260 characters or more.
- Photos that are open in another program, missing, or changed since the last scan, and groups where that is true of the photo to keep.

## Known limits

- A look-alike that another program swapped for a file with the same size and date can go unnoticed if the start of the file is unchanged (and, above 128 KB, the end). It goes to the Recycle Bin, where you can restore it.
- If another program replaces a photo and puts the old one back while RulZ is checking it, its names and albums can end up on the wrong one of the two files. Neither file is lost. Don't remove duplicates while a sync program is busy in the same folder.

## The one-time background read

RulZ reads every photo added before 1.13.0 once more after a scan, shown as *Reading photo details...*. It collects what it needs to compare photos, dates from 1800 to 1900, and where the photo was taken (stored for a later version). Until it finishes, the **Look alike** list says how many photos are left.
