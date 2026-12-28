# RulZ File Manager: design

A file manager for Windows 11 that should grow into a replacement for Windows File Explorer and later get functions for
the other RulZ apps. The first version is the base: Explorer's layout in the RulZ look, the everyday file actions, picture
thumbnails and search in a folder. Not in it: tabs, a preview pane, permanent delete, undo, zip files,
RulZ functions.

Electron, React and plain CSS with the design guide's files (`src/renderer/src/guide/`), so that it can become a module of
RulZ AI Studio. All file work is in the main process; the window only calls `window.files` (`src/shared/types.ts`).

## Rules for the user's files

These come before speed and before convenience.

1. **Delete means the Recycle Bin** (`shell.trashItem`). If Windows cannot recycle something (a network drive, a USB stick),
   it stays and the user is told. Windows may delete for good, without a word, what is larger than the drive's Recycle Bin or
   on a drive set to "Don't move files to the Recycle Bin". So before every recycle the app reads the drive's own setting
   (`HKCU\...\Explorer\BitBucket\Volume\{guid}`: `MaxCapacity` in MB, `NukeOnDelete`; and the `NoRecycleFiles` policy) and
   refuses, with the reason, when the setting is on, the item (a folder: all of it) is larger than the limit, or its size could
   not be counted completely. Without a stored limit for a fixed drive, 4% of the drive's size is taken, which is under
   Windows' own default. A drive whose volume cannot be found is refused. Afterwards the path is looked at again: only a path
   that is gone counts as recycled. What is in a drive's `$RECYCLE.BIN` already is refused, and a search does not go in there.
   Nothing in the app deletes for good, except rule 5 and unfinished copies that the running operation itself made with
   exclusive create. Files are never removed by a name pattern, and there is no clean-up after a crash.
2. **Nothing is replaced without a question.** Node's `rename` replaces an existing file silently, so the target is looked up
   (`lstat`) right before every rename. A finished copy gets its final name with a hard link (`link` fails when the name is
   taken) and then loses its temporary name; where links are not supported, by look-up and rename. Folders are made with plain
   `mkdir`; a taken name is a conflict. "Name (2)" and "- Copy" names are taken the same way, with a retry on the next number.
   A rename that only changes capitals is allowed when the existing entry is the source itself (same `dev` and `ino`).
3. **Replace is for files only and can be undone from the Recycle Bin.** Both sides must be plain files, not links, and not the
   same file (`dev` and `ino`, or the real path where `ino` is 0); otherwise that item is left out with a message. Order: copy
   completely to a temporary name in the target folder, recycle the old file, give the new one its name. If the old one
   cannot be recycled, the temporary file is removed and the old one stays. There is no cancel point between the last two
   steps. If the last one fails, the temporary file stays and the message says where both are. A move on the same drive
   renames the source to the temporary name instead of copying, and back if the old file cannot be recycled.
4. **Folders are never merged or replaced.** When either side of a clash is a folder, "Replace" keeps both ("Name (2)").
5. **Move to another drive** (known by the EXDEV error of the rename, not by letters): copy a file and flush it to the disk,
   give it its final name, check that it has the source's size and that the source still has the size and modified time it had
   before, then remove that one source file. Source folders are removed from the inside out with a plain `rmdir`, each looked
   up first so that a link is never removed; it fails when something is left. Never a recursive delete of a source.
6. **Links:** a symbolic link or junction is never followed when copying, moving, searching or counting. A same-drive move
   renames the link itself. A copy leaves links out and reports them, so rule 5 leaves them, and their folders, at the source.
   Links are not recycled in this version: refused with a message.
7. **A folder cannot go into itself** or into a folder inside it (compared by real path, ignoring case).
8. **Cancel** stops between files, or inside a big file. Only the unfinished temporary copy is removed; finished ones stay.
9. One problem does not stop the rest; each is listed at the end with the file and a plain reason.
10. Source and target are checked again before each step that replaces or removes. A clash that was not in the question the
    user answered is left out and reported, never replaced. Several sources with the same name are part of the question; what the
    paste itself has put there is never replaced.
11. Paths must be absolute. Drive roots, share roots and an empty path cannot be renamed, moved or recycled. A new name is one
    name: no `\ / : * ? " < > |`, no control characters, not `.` or `..`, no reserved name (CON, NUL, COM1, ...), no space or
    dot at the end.
12. A clipboard whose "Preferred DropEffect" is missing or cannot be read means copy, never move.

Copying into the same folder makes "Name - Copy", then "Name - Copy (2)". "Keep both" makes "Name (2)", "Name (3)".

Every copy is made under a temporary name first. Files under 64 MB are copied with `copyFile`; larger ones in 4 MB pieces, for
the progress bar and Cancel, with the modified time and the `Zone.Identifier` stream (Windows' "came from the internet" mark)
kept. Other extra streams, attributes and the creation time of such a large file are not kept. One operation runs at a time; others
wait. Closing the last window during an operation asks first; when another window is open, that one shows what did not work.

## Windows parts

- **Clipboard:** the Windows clipboard is the only one, so copy and paste work to and from File Explorer. It is read and
  written by a short `powershell.exe` call (file drop list and "Preferred DropEffect"); paths go through stdin as UTF-8 JSON,
  never into the command line. After a move that was pasted completely, the clipboard is emptied if it is still the same.
- **Hidden files:** Node does not know the Hidden attribute. `cmd.exe /d /u /c dir /a:h /b` runs with the folder as its working
  directory (no path in the command) and gives the names. Skipped for network paths, where cmd cannot work.
  A search asks this way for the first 16 folders with results, and for all others together with one PowerShell call at a time.
- **Drives:** `System.IO.DriveInfo` through PowerShell, with a time limit. When a window comes back to the front, only the free
  space of the fixed and removable drives is looked up (`statfs`, no program). PowerShell makes the list again when it is over a
  minute old, when Windows told about a new or removed device (`WM_DEVICECHANGE`), or when a drive is gone or has another size.
- **Changes in the open folder:** `fs.watch` tells the names. The names in the folder and the hidden ones are read each time, but
  files that did not change are not looked at again. Everything is read when that is not certain: no name, a name that is in
  neither list (it may be a short 8.3 name), more than 200 names, a watcher that was away, another folder at the same path, a
  network folder. Files written to in the hour before, folders and links are always read again. So are all files after F5 and
  after an operation.
- **Thumbnails:** `nativeImage.createThumbnailFromPath`, the thumbnails Windows makes itself. At most 4 at a time, only for
  tiles in view, kept in memory (limited). Asked for in three sizes (128, 256, 512), whatever the size slider says, so that moving
  it needs few new ones. They come in the picture's own shape, and are drawn so.
- **Dragging out:** `webContents.startDrag` from the main process. Electron offers copy and link only, so another app can never
  move the files. It does nothing without a picture, so the app's icon stands in. In background mode the drag is only logged: a
  real one would follow the user's own mouse.
- **Dropping in** (`drop.ts`): always a copy, through the same checked call as Paste (`dropCheck`, then `paste`). The window answers
  "copy" to Windows, never "move": the app the files come from would then delete them itself. What is dropped on the folder it is
  in already is left alone, so a slip of the mouse makes no second copies.
- **Git pull** (`git.ts`): `git.exe` by its full path from the PATH, never by its bare name (Windows could run one that lies in the
  repo). `pull --no-rebase --ff-only`: no merge, no rebase, no conflicts, whatever the person's settings say. Whether a folder is in
  a repo is only a look for `.git` in it and above it; no program is started to open a menu.
  A pull runs the repo's hooks, filters and settings, as in a terminal (Git LFS needs them); the README warns about repos from strangers. The watchers in the repo are let go
  meanwhile. `GIT_TERMINAL_PROMPT=0`, as nobody would see the question; Git Credential Manager's own window still works.
- `RULZ_BACKGROUND=1` opens the window minimized without focus, as in every RulZ app.

## The window

A 72px rail (mark, help, theme, settings: the guide's rail for an app with one screen), then:

- **Row 1:** back, forward, up, refresh; the address bar (a path of buttons; a click beside them, Ctrl+L or Alt+D makes it a
  text field); search.
- **Row 2:** New folder, Cut, Copy, Paste, Rename, Delete; at the right Sort and Details / Icons.
- **Left:** Home, Desktop, Downloads, Documents, Pictures, Music, Videos; then **Pinned** (when there are any), and
  **This PC** with the drives and their free space. Pins are in `settings.json` and change only through `pin` in the main process,
  so that two windows do not undo each other. They follow a rename made in the app.
  The view of each folder (`folderViews`, at most 2,000 folders) works the same way, through `setFolderView`.
- **Middle:** the list. Details has Name, Date modified, Type and Size columns, 40px rows; a click on a column head sorts.
  Folders come first. Names sort as in Explorer (2 before 10). Only visible rows are drawn, so 20,000 files stay quick.
- **Bottom:** the number of items, what is selected and its size; the progress of a copy with Cancel.

Selection and keys are Explorer's: click, Ctrl+click, Shift+click, arrows, Home, End, Page Up/Down, typing a name's first
letters, Ctrl+A, Enter, F2, Delete, Ctrl+C / X / V, Ctrl+Shift+N, Ctrl+N (new window), F5, Alt+Left / Right / Up, Backspace,
Ctrl+F, Esc, and the mouse's back and forward buttons. Right-click opens a menu for the selection or the folder.

**Adding an action** (this is where RulZ functions will go): every command is one entry in `src/renderer/src/actions.ts` with
its name, icon, key, when it applies and what it does. The toolbar, the right-click menu and the keys all read that list.
