# RulZ File Manager

A file manager for Windows 11. It looks and works like File Explorer, in the RulZ look, and it is the base for a file
manager that later gets functions for the other RulZ apps.

It does not replace File Explorer on your PC: Windows still opens folders with File Explorer unless you change that
yourself.

## Recent versions

- **0.7.7**: when a rename fails near the bottom of the list, the list scrolls so that you can read why
  (`RulZ-File-Manager-Setup-0.7.7.exe`).
- **0.7.6**: fixes from an audit of the screens. Settings and other boxes stay inside a small window and scroll. When
  the folder you are in is deleted or unplugged, you go to the folder above instead of seeing its old list. A long path
  has a **…** button that lists the folders above.

  The focus ring is easier to see at page sizes below 100%, and the keyboard focus is no longer lost after Dismiss,
  Cancel or Settings. A greyed Git pull says why, and long rename messages are no longer cut off
  (`RulZ-File-Manager-Setup-0.7.6.exe`).
- **0.7.5**: speed fixes from an audit. Pasting many small files takes about a quarter less time: the app asks once
  whether their folder is the one you paste into, not again for every file (`RulZ-File-Manager-Setup-0.7.5.exe`).

<details>
<summary>Versions 0.1.0 to 0.7.4</summary>

- **0.7.4**: speed fixes from an audit. The Details view reacts faster when you scroll, hold an arrow key or type in the
  search field: 3 ms instead of 20 ms for a letter with 20,000 files (measured on a Linux server's processor).

  A folder that keeps changing is much less work to keep up to date: after a change only new and changed files are
  looked at again, not all of them (network folders are still read completely). Coming back to the window no longer
  starts a PowerShell each time (`RulZ-File-Manager-Setup-0.7.4.exe`).
- **0.7.3**: fixes from an audit of the screens. A question starts on its answer button, so Enter answers it (before, it
  closed the question). While the message about a folder that could not be opened shows, keys no longer act on the files
  behind it, and Esc closes it. A search that matches only hidden items says so
  (`RulZ-File-Manager-Setup-0.7.3.exe`).
- **0.7.2**: fixes from an audit. A search with many hits no longer leaves out some files, and a search from the top of a
  drive no longer lists what is in the Recycle Bin. A folder on a slow drive that keeps changing stays up to date, and
  pasting into it is no longer held up. When several files you paste have the same name, the app asks, and **Keep both**
  gives them numbers. **Back** no longer gets stuck on a folder that is gone (`RulZ-File-Manager-Setup-0.7.2.exe`).
- **0.7.1**: the setup no longer crashes now and then right after its start, before it installed anything. The app itself works as before
  (`RulZ-File-Manager-Setup-0.7.1.exe`).
- **0.7.0**: drop files and folders into the app (`RulZ-File-Manager-Setup-0.7.0.exe`).
- **0.6.0**: drag files and folders to other apps (`RulZ-File-Manager-Setup-0.6.0.exe`).
- **0.5.0**: each folder remembers Details or Icons (`RulZ-File-Manager-Setup-0.5.0.exe`).
- **0.4.0**: a slider for the size of the thumbnails, and thumbnails in the shape of the picture
  (`RulZ-File-Manager-Setup-0.4.0.exe`).
- **0.3.0**: pin folders to the sidebar (`RulZ-File-Manager-Setup-0.3.0.exe`).
- **0.2.0**: **Git pull** in the right-click menu of a folder (`RulZ-File-Manager-Setup-0.2.0.exe`).
- **0.1.0**: the first version. A sidebar with your folders and drives, back, forward, up and an address bar you can type
  into, Details and Icons views with sorting, picture thumbnails, and a search in a folder and its subfolders. You can open,
  copy, cut, paste, rename, make folders and delete to the Recycle Bin. Copy and paste work with File Explorer
  (`RulZ-File-Manager-Setup-0.1.0.exe`).

</details>

## Install

1. Open the launcher, pick **RulZ File Manager** under **Files** and press **Install**. Updates come the same way.
2. Or download `RulZ-File-Manager-Setup-<version>.exe` from the
   [Releases page](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases) (tag `file-manager-v<version>`) and run
   it. You can choose the folder, and it can be removed from Windows Settings.

It needs Windows 11. It needs no Python or graphics card. Only Git pull needs Git for Windows.

## What it does

- **Sidebar:** Home, Desktop, Downloads, Documents, Pictures, Music and Videos, and **This PC** with your drives and how
  much space each has left.
- **Drag to other apps.** Drag files and folders from the list into another app, a folder in File Explorer or the desktop.
  They are copied or used there; the originals always stay where they are.
- **Drop files into the app.** Drag files and folders from File Explorer, another app or the app itself onto the open folder, a
  folder in the list or one in the sidebar. They are copied; the originals always stay. When a name is taken, the app asks first.
- **Pinned folders.** Right-click a folder, or the empty space of the folder you are in, and pick **Pin to sidebar**. It stays
  in the sidebar under **Pinned**. Right-click it there to open it in a new window or to unpin it; the folder itself stays.
- **Address bar:** a button for each folder in the path. Click beside the buttons, or press Ctrl+L, to type a path. When a path is too long for the bar, the **…** button at its left lists the folders above.
- **Details and Icons:** Details has the columns Name, Date modified, Type and Size, and a click on a column's head sorts
  by it. Folders come first, and names sort the way Explorer sorts them (2 before 10). Icons shows picture thumbnails,
  each in the picture's own shape; the slider beside **Sort** sets their size, from 64 to 384 pixels.
  Each folder remembers which of the two you used last; **Settings** has the one for folders you have not switched yet.
- **Search in folder:** type in the search box to find files and folders by name, here and in all subfolders.
- **File actions:** New folder, Cut, Copy, Paste, Rename and Delete, in the toolbar and in the right-click menu.
- **File Explorer works with it:** copy and paste use the Windows clipboard, so you can copy in one program and paste in
  the other.
- **Git pull.** Right-click a folder that is in a Git repo, or the empty space of the folder you are in, and pick **Git pull**.
  In a folder that is not in a Git repo the item is greyed and says so.
  You are told how many new commits came in, or what went wrong. It needs Git for Windows.
- **Dark and light theme.**

The keys, and how the app protects your files, are on [Keys and file safety](File-Manager-Keys-and-File-Safety).

## What it cannot do yet

- It does not replace File Explorer as the program Windows uses to open folders.
- Dragging always copies: to move files, use Cut and Paste. No tabs, no preview pane.
- No permanent delete and no undo.
- No zip files.
- No functions for the other RulZ apps yet.

## Run it from source

The source is in [apps/rulz-file-manager](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/tree/main/apps/rulz-file-manager).
It needs Node.js 22 or newer: run `install.bat` once, then `run.bat`. The
[README](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/rulz-file-manager/README.md#readme) has the
rest.
