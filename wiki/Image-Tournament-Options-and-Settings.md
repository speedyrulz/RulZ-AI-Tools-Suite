# Options and Settings

## What happens to the loser

The **Loser** dropdown sets what happens to the image you didn't pick:

| Choice | What it does | Undo? |
|---|---|---|
| **Move to Losers folder** (default) | Moves the file to a Losers folder | Yes, the file is moved back |
| **Send to Recycle Bin** | Sends the file to the Windows Recycle Bin. If Windows can't recycle it, the file is left alone (see below). | No (but you can restore it from the Recycle Bin yourself) |
| **Delete permanently** | Deletes the file for good, without the Recycle Bin. The app asks you to confirm when you choose this option, and again at the first pick after it starts if this option is still selected from last time. | No |
| **Leave in place** | Doesn't touch the file. Use it if you only want to find a favorite. | Yes |

A pick that recycled or deleted its loser also ends undo for every pick before it.

If the loser can't be handled (it is open in another program, or its drive isn't connected), the app tells you and the pick isn't recorded.

### When the Recycle Bin can't be used

Windows can't recycle some files, and would delete them for good without asking:

- images on a network drive or on most USB sticks
- files too big for the Recycle Bin
- files with a path longer than 260 characters
- files on a drive whose Recycle Bin is set to remove files immediately

The app leaves such an image where it is instead, tells you, and doesn't record the pick. To handle images there, choose *Move to Losers folder* or, if you really mean it, *Delete permanently*.

### The same file under two names

A file can sometimes be added twice under different names, such as a mapped drive letter and its network path, or a hard link. If it meets itself in a match, the loser is only taken out of the tournament. The file isn't moved or deleted, because it is also the winner.

Some network drives can't tell files apart this way; there, two images with the same name, size and date count as the same file, so such a loser is left in place too.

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
| **Hide names until there is a champion** (under **More**) | Hide file names and sizes during a match. Images you add are shuffled; turned on before the first pick, it shuffles the ones already there too. |
| **Show generation settings** (under **More**, or in the new look's Settings; key `I`) | Show what each image was made with ([more](Image-Tournament-Comparing-Images#generation-settings)). Off until you turn it on. |
| **Light mode** | Switch between the dark look and a light look with a white background. It switches immediately and is remembered. |

## Where settings are stored

Settings and your tournament progress are saved in `%APPDATA%\RulZ Image Tournament`:

- `settings.ini` holds your options (including the Loser choice, the Losers folder, the view and whether generation settings show), the window position, the look, the page size and the folder you last added from.
- `tournament.txt` holds the tournament in progress, so it can be resumed.
- `results-<number>.txt` holds the matches of that tournament, for the standings, with the model, sampler and LoRA names of the images. Prompts are not in it. It goes when the tournament does.
- `startup.profile` is a note .NET keeps to start the app faster. It is made again if you delete it.
- `picks.txt` and `launches.txt` appear now and then. They hold picks and images not saved yet, so nothing is lost after a crash.
- `tournament.txt.unreadable-<date>` is a damaged saved tournament the app set aside.

To remove them, close the app and delete that folder. If you installed from the source with `install.bat`, `uninstall.bat` offers to do it for you. A folder you set with `RULZ_TOURNAMENT_DATA` (below) you delete yourself.

### Keep the data somewhere else

Set the `RULZ_TOURNAMENT_DATA` environment variable to a folder before starting the app. It then uses `<that folder>\RulZ Image Tournament` and leaves the normal settings alone. That's handy for a portable copy on a USB drive:

```bat
set RULZ_TOURNAMENT_DATA=D:\Portable\TournamentData
"RulZ Image Tournament.exe"
```
