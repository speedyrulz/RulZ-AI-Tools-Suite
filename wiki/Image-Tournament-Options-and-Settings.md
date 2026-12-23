# Options and Settings

## What happens to the loser

The **Loser** dropdown sets what happens to the image you didn't pick:

| Choice | What it does | Undo? |
|---|---|---|
| **Move to Losers folder** (default) | Moves the file to a Losers folder | Yes, the file is moved back |
| **Send to Recycle Bin** | Sends the file to the Windows Recycle Bin. If Windows can't recycle it, the file is left alone (see below). | No (but you can restore it from the Recycle Bin yourself) |
| **Delete permanently** | Deletes the file for good, without the Recycle Bin. The app asks you to confirm when you choose this option, and again at the first pick after it starts if this option is still selected from last time. | No |
| **Leave in place** | Doesn't touch the file. Use it if you only want to find a favorite. | Yes |

### When the Recycle Bin can't be used

Windows can't recycle some files: images on a network drive or on most USB sticks, files too big for the Recycle Bin, files with a path longer than 260 characters, and files on a drive whose Recycle Bin is set to remove files immediately. Windows would delete those for good without asking. The app leaves such an image where it is instead, tells you, and doesn't record the pick. To handle images there, choose *Move to Losers folder* or, if you really mean it, *Delete permanently*.

### The same file under two names

A file can sometimes be added twice under different names, such as a mapped drive letter and its network path, or a hard link. If it meets itself in a match, the loser is only taken out of the tournament. The file isn't moved or deleted, because it is also the winner. Some network drives can't tell files apart this way; there, two images with the same name, size and date count as the same file, so such a loser is left in place too.

### Choosing the Losers folder

Type or **Browse…** to a folder in the box next to the dropdown. The box is only used, and can only be changed, with *Move to Losers folder*.

- **Empty (default):** a folder named `Losers` is created next to each image.
- **A full path** such as `D:\Rejects`: every loser goes to that one folder.
- **A relative name** such as `Rejects`: that folder is created next to each image.
- **A name starting with `\`** such as `\Rejects`: that folder at the root of each image's own drive.

Environment variables such as `%USERPROFILE%\Rejects` work. Quotes around the path and a trailing `\` are ignored. `.` (the image's own folder) leaves losers where they are.

A file is never overwritten. If a file with the same name is already in the Losers folder, the loser is saved as `name (2).jpg`.

## Other options

| Option | What it does |
|---|---|
| **Subfolders** | When adding a folder, also include the images in its subfolders. The Losers folder and hidden folders (such as `$RECYCLE.BIN` at the root of a drive) are skipped, and each folder is scanned only once, even when a link or junction leads back to it. |
| **Shuffle** | Randomize the order of newly added images instead of using file-name order. |
| **Keep zoom** | Keep the zoom and position from one match to the next. |
| **Light mode** | Switch between the dark look and a light look with a white background. It switches immediately and is remembered. |

## Where settings are stored

Settings and your tournament progress are saved in `%APPDATA%\RulZ Image Tournament`:

- `settings.ini` holds your options (including the Loser choice, the Losers folder and Side by Side or Split), the window position and the look.
- `tournament.txt` holds the tournament in progress, so it can be resumed.
- `startup.profile` is a note .NET keeps to start the app faster. It is made again if you delete it.

To remove them, run `uninstall.bat` and answer **y** when it asks, or just delete that folder.

### Keep the data somewhere else

Set the `RULZ_TOURNAMENT_DATA` environment variable to a folder before starting the app. It then uses `<that folder>\RulZ Image Tournament` and leaves the normal settings alone. That's handy for a portable copy on a USB drive:

```bat
set RULZ_TOURNAMENT_DATA=D:\Portable\TournamentData
"RulZ Image Tournament.exe"
```
