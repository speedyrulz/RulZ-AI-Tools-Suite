# RulZ File Manager

A file manager for Windows 11. It looks and works like File Explorer, in the RulZ look, and it is the base for a file
manager that later gets functions for the other RulZ apps. Part of the RulZ AI Tools family.

It has the everyday things: browse folders and drives, open files, copy, cut, paste, rename, make folders,
delete to the Recycle Bin, picture thumbnails, a search in the folder you are in, pinned folders and Git pull. It does not replace File Explorer
on your PC: Windows still opens folders with File Explorer unless you change that yourself.

**[Download](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases)** (or install it from the [RulZ AI Tools Suite](https://github.com/speedyrulz/RulZ-AI-Tools-Suite) launcher, under **Files**) · **[Wiki](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/File-Manager)**

## Install

- **From the launcher:** open RulZ AI Tools Suite, pick **RulZ File Manager** under **Files** and press **Install**.
  Updates come the same way.
- **From the setup file:** download `RulZ-File-Manager-Setup-<version>.exe` from the
  [releases page](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases) (look for the tag `file-manager-v<version>`)
  and run it. You can choose the folder. It can be removed from Windows Settings.

## What it does

- **Sidebar** with Home, Desktop, Downloads, Documents, Pictures, Music and Videos, and **This PC** with your drives and
  how much space each has left.
- **Drag to other apps.** Drag files and folders from the list into another app, a folder in File Explorer or the desktop.
  They are copied or used there; the originals always stay where they are.
- **Drop files into the app.** Drag files and folders from File Explorer, another app or the app itself onto the open folder, a
  folder in the list or one in the sidebar. They are copied; the originals always stay. When a name is taken, the app asks first.
- **Pinned folders.** Right-click a folder, or the empty space of the folder you are in, and pick **Pin to sidebar**. It stays
  in the sidebar under **Pinned**. Right-click it there to open it in a new window or to unpin it; the folder itself stays.
- **Back, forward, up and refresh**, and an address bar made of buttons for each folder. Click beside the buttons (or
  press Ctrl+L) to type a path. When a path is too long for the bar, the **…** button at its left lists the folders above.
- **Details and Icons views.** Details has the columns Name, Date modified, Type and Size; click a column's head to sort
  by it. Folders come first, and names sort the way Explorer sorts them (2 before 10). Icons shows picture thumbnails,
  each in the picture's own shape; the slider beside **Sort** sets their size, from 64 to 384 pixels.
  Each folder remembers which of the two you used last; **Settings** has the one for folders you have not switched yet.
- **Search in folder.** Type in the search box to find files and folders by name, in the folder you are in and all its
  subfolders. `*` and `?` work as wildcards.
- **File actions:** New folder, Cut, Copy, Paste, Rename and Delete in the toolbar and in the right-click menu.
- **Works with File Explorer.** Copy and paste use the Windows clipboard, so you can copy in one and paste in the other.
- **Git pull.** Right-click a folder that is in a Git repo, or the empty space of the folder you are in, and pick **Git pull**.
  In a folder that is not in a Git repo the item is greyed and says so.
  You are told how many new commits came in, or what went wrong. It needs Git for Windows.
- **Dark and light theme.** Switch with the theme button in the rail at the left.

## Keys

| Key | What it does |
| --- | --- |
| Enter | Open the selected file or folder |
| F2 | Rename |
| Delete | Move the selection to the Recycle Bin |
| Ctrl+C, Ctrl+X, Ctrl+V | Copy, cut, paste |
| Ctrl+Shift+N | New folder |
| Ctrl+N | New window |
| Ctrl+A | Select everything |
| Ctrl+L or Alt+D | Type a path in the address bar |
| Ctrl+F | Search in this folder |
| F5 | Refresh |
| Alt+Left, Alt+Right, Alt+Up | Back, forward, up one folder |
| Backspace | Back |
| Arrows, Home, End, Page Up, Page Down | Move the selection |
| Typing letters | Jump to the item that starts with them |
| Shift+click, Ctrl+click | Select a range, or add one item |
| Esc | Cancel what is open: the search, the address field, a question, the message about a folder that could not be opened |
| Mouse back and forward buttons | Back and forward |

## How your files are kept safe

- **Delete goes to the Recycle Bin**, so you can bring it back. If Windows cannot recycle something (a network drive or a
  USB stick, for example), the file stays where it is and you are told. Nothing here deletes a file for good.
- **Too big for the Recycle Bin? Then it stays.** Windows can delete a file for good, without a word, when it is larger than
  the drive's Recycle Bin. RulZ File Manager checks the drive's limit first, and says so instead of deleting. To delete such
  a file, use File Explorer, or raise the limit in the Recycle Bin's properties.
- **Nothing is replaced without a question.** If a file with the same name is already there, you choose: keep both (the new
  one gets a name like "Name (2)"), replace it, or skip it. The app also asks when several of the files you paste have
  the same name.
- **A replaced file can be brought back.** The new file is copied completely first, then the old one goes to the Recycle
  Bin, and only then does the new one take its name. If the old one cannot be recycled, the old one stays and the new
  copy is removed.
- **Folders are never merged or replaced.** If a folder's name is taken, both are kept ("Name (2)").
- **Moving to another drive copies first.** The copy is checked (same size, and the original has not changed in the
  meantime) before the original is removed. Folders are removed only when they are empty.
- **Shortcuts to folders (links and junctions) are never followed** when copying, moving or searching, so a copy cannot
  wander into places you did not choose. A copy leaves them out and tells you. Links cannot be deleted in this version.
- **A folder cannot be put inside itself.** Drive roots (such as `C:\`) cannot be renamed, moved or deleted.
- **Cancel** stops between files, or inside a big file. A half-finished copy is removed; the files that were finished
  stay.
- **Git pull never merges.** It pulls the whole repo the folder is in, and only when your branch can simply move forward. If you
  and the server both have new commits, or a file you changed would be overwritten, it stops and changes none of your files.
  As in a terminal, a repo's own settings and hooks can start programs during a pull: do not pull in a repo folder that you
  got from someone you do not trust, such as one from a zip file.
- **One problem does not stop the rest.** At the end you get a list of what did not work, with the file and a plain
  reason.

Copying a file into its own folder makes "Name - Copy", then "Name - Copy (2)".

## What it cannot do yet

- It does not replace File Explorer as the program Windows uses to open folders.
- Dragging always copies: to move files, use Cut and Paste. No tabs, no preview pane.
- No permanent delete (Shift+Delete) and no undo.
- No zip files.
- No functions for the other RulZ apps yet. Every command is one entry in `src/renderer/src/actions.ts`, which is where
  they will go.

## Run from source

You need Node.js 22 or newer.

```
install.bat        installs what the app needs and builds it
run.bat            starts the app
run.bat dev        starts it with hot reload
```

Or with npm: `npm install`, `npm run dev`, `npm test`, `npm run typecheck`, `npm run build:win` (the Windows setup file).
The design and the rules for files are in [docs/design.md](docs/design.md).

## License

Open source under the [MIT License](LICENSE).

The RulZ name and logo are excluded from the MIT License; all rights reserved. If you fork or redistribute this
project, remove or replace the RulZ branding. See [LOGO-NOTICE.md](LOGO-NOTICE.md).
